import asyncio
import time
import torch
import json
import io
import msgspec
import grpc
import copy
import traceback
import requests
import os
from grpc import aio
from concurrent import futures
from typing import Any, Awaitable, Dict, List, Optional, Set, Tuple, Union
from vllm.executor.mp_distributed_executor import MultiprocessingDistributedExecutor
from vllm.executor.multiproc_worker_utils import (
    ProcessWorkerWrapper, ResultHandler, WorkerMonitor,
    set_multiprocessing_worker_envs)
from vllm.utils import (_run_task_with_lock, get_distributed_init_method,
                        get_ip, get_open_port, make_async)
from vllm.config import VllmConfig
from vllm.model_executor.layers.sampler import SamplerOutput
from vllm.distributed import get_pp_group
from vllm.sequence import IntermediateTensors, ExecuteModelRequest, SequenceStage, SequenceGroupMetadata
from molink.worker.worker_base import MolinkWorkerWrapperBase
from molink.config import MolinkConfig
from molink.comm.proto import comm_pb2, comm_pb2_grpc
from molink.comm.comm_handler import CommService
from molink.comm.dht import DHTNode, find_unbind_port, extract_ip
from molink.comm.pipeline_manager import PipelineManager
import threading
import queue
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
import multiprocessing as mp
import molink.distributed.parallel_state as P
from molink.utils.logger import TensorLogger
import time

mp.set_start_method('spawn', force=True)

class MultiprocessingDeliver(mp.Process):
    def __init__(self, enable_chunk=False):
        super().__init__()
        self.process_queue = mp.Queue(maxsize=100)
        self.channel_to_next_server = None
        self.preset_next_server = None
        self.loop = None
        self.time_logger = TensorLogger(extract_ip())
        
        # 设置中间张量的传输方式
        self.enable_chunk = enable_chunk
        self.chunk_size = 256 * 1024
        self.bandwidth = None
        self.bandwidth_update_interval = 30  # 30s
        self.bandwidth_ready = None
        self.only_schedule = False # 默认False
        
        # 任务优先级管理
        self.high_priority_queue = None
        self.low_priority_queue = None
        self.execution_lock = None
        self.no_high_priority_task = None
        
        # 任务统计
        self.stats = {
            'high_priority_processed': 0,
            'low_priority_processed': 0,
            'errors': 0,
            'preemptions': 0
        }
        
        print(f'Enable chunk: {self.enable_chunk}')

    def _establish_conn_with_next_server(self, next_server):
        # will be trigger during the ever first run
        try:
            if self.channel_to_next_server is not None:
                del self.channel_to_next_server
            self.channel_to_next_server = aio.insecure_channel(next_server,
                                    options=[
                                        ('grpc.max_send_message_length', 200 * 1024 * 1024),  # 200MB
                                        ('grpc.max_receive_message_length', 200 * 1024 * 1024)  # 200MB
                                    ])
        except Exception as e:
            print('Encounter the following exception: {}'.format(e))
            traceback.print_exc()

    def mp_serialize_intermediate_tensors(self, intermediate_tensors, execute_model_req):
        len_seq_group = len(execute_model_req.seq_group_metadata_list)
        for i in range(len_seq_group):
            seq_data_dict = execute_model_req.seq_group_metadata_list[i].seq_data
            for idx, seq_data in seq_data_dict.items():
                seq_data._prompt_token_ids = list(seq_data._prompt_token_ids)
                seq_data._output_token_ids = list(seq_data._output_token_ids)
                seq_data_dict[idx] = seq_data
            execute_model_req.seq_group_metadata_list[i].seq_data = seq_data_dict

        tensors_buffer = io.BytesIO()
        torch.save(intermediate_tensors, tensors_buffer)
        grpc_intermediate_tensors = tensors_buffer.getvalue()
        
        execute_model_req.async_callback = None
        emq = msgspec.json.encode(execute_model_req)
        
        return emq, grpc_intermediate_tensors

    async def mp_async_transmit_dispatcher(self, request_stage, bytes_emr, grpc_intermediate_tensors, grpc_metadata, virtual_engine, next_server):
        try:            
            task = {
                'bytes_emr': bytes_emr,
                'grpc_intermediate_tensors': grpc_intermediate_tensors,
                'grpc_metadata': grpc_metadata,
                'virtual_engine': virtual_engine,
                'next_server': next_server
            }
            if not self.enable_chunk or request_stage == SequenceStage.DECODE:
                # 高优先级任务
                await self.high_priority_queue.put(task)
                self.no_high_priority_task.clear()
            else:
                # 低优先级任务
                await self.low_priority_queue.put(task)
                
        except Exception as e:
            print(f'Async transmit error: {e}')
            traceback.print_exc()
    
    async def _task_scheduler(self):
        try:
            while True:
                if not self.high_priority_queue.empty():
                    task = await self.high_priority_queue.get()
                    asyncio.create_task(self._execute_high_priority_task(task))
                    self.high_priority_queue.task_done()
                elif not self.low_priority_queue.empty():
                    task = await self.low_priority_queue.get()
                    if self.only_schedule:
                        asyncio.create_task(self._execute_high_priority_task(task))
                    else:
                        asyncio.create_task(self._execute_low_priority_task(task))
                    self.low_priority_queue.task_done()
                else:
                    await asyncio.sleep(0.01)

        except Exception as e:
            print(f'Task scheduler error: {e}')
            traceback.print_exc()

    async def _execute_high_priority_task(self, task):
        try:
            async with self.execution_lock:
                await self._do_async_transmit_by_total(
                    task['bytes_emr'],
                    task['grpc_intermediate_tensors'],
                    task['grpc_metadata'],
                    task['virtual_engine'],
                    task['next_server']
                )
            self.stats['high_priority_processed'] += 1
            # 检查是否还有高优先级任务
            if self.high_priority_queue.empty():
                self.no_high_priority_task.set()

        except Exception as e:
            print(f'High priority task error: {e}')
            self.stats['errors'] += 1

    async def _execute_low_priority_task(self, task):
        try:
            await self._do_async_transmit_chunk_with_preemption(
                task['bytes_emr'],
                task['grpc_intermediate_tensors'],
                task['grpc_metadata'],
                task['virtual_engine'],
                task['next_server']
            )
            self.stats['low_priority_processed'] += 1
            
        except Exception as e:
            print(f'Low priority task error: {e}')
            self.stats['errors'] += 1

    async def _task_monitor(self):
        if not self.enable_chunk:
            return
        try:
            while True:
                await asyncio.sleep(60)
                print(f"任务统计: 高优先级任务处理数: {self.stats['high_priority_processed']}, "
                    f"低优先级任务处理数: {self.stats['low_priority_processed']}, "
                    f"错误数: {self.stats['errors']}, "
                    f"抢占次数: {self.stats['preemptions']}")
        except asyncio.CancelledError:
            print("监控任务被取消")
        except Exception as e:
            print(f"监控任务错误: {e}")
            traceback.print_exc()

    # PushIntermediateTensorsByChunkUnary
    async def push_intermediate_tensors_by_chunk_unary_wapper(self, stub, tensor_chunk_data, data, timestamp, batch_index):
        # grpc只能用await，所以单独封装一层
        try:
            resp = await stub.PushIntermediateTensorsByChunkUnary(tensor_chunk_data)
            if resp.res!= 1:
                print(f"Chunk 传输错误: {resp.res}")
            await self.time_logger.log_send(data, timestamp, "prefill", batch_index)
        except Exception as e:
            print(f'Async transmit error: {e}')
            traceback.print_exc()
            
    # PushIntermediateTensors
    async def push_intermediate_tensors_wapper(self, stub, grpc_request_data, data, timestamp, batch_index):
        try:
            resp = await stub.PushIntermediateTensors(grpc_request_data)
            if resp.res!= 1:
                print(f"Total 传输错误: {resp.res}")
            await self.time_logger.log_send(data, timestamp, "decode", batch_index)
        except Exception as e:
            print(f'Async transmit error: {e}')
            traceback.print_exc()

    async def _do_async_transmit_chunk_with_preemption(self, bytes_emr, grpc_intermediate_tensors, grpc_metadata, virtual_engine, next_server):
        """可被打断的分块传输方法"""
        lock_held = False
        try:
            await self.execution_lock.acquire()
            lock_held = True
            if self.preset_next_server != next_server:
                self._establish_conn_with_next_server(next_server)
                self.preset_next_server = next_server
            
            if not self.bandwidth_ready.is_set():
                await self.bandwidth_ready.wait()      
            stub = comm_pb2_grpc.CommServiceStub(self.channel_to_next_server)
            
            grpc_metadata = json.dumps(grpc_metadata).encode('utf-8')
            # 首先发送元数据
            metadata = comm_pb2.TensorMetadata(
                execute_model_request=bytes_emr,
                grpc_metadata=grpc_metadata,
                virtual_engine=virtual_engine
            )
            tensor_chunk_data = comm_pb2.TensorChunkData(metadata=metadata)
            timestamp = time.time_ns()
            asyncio.create_task(self.push_intermediate_tensors_by_chunk_unary_wapper(stub, tensor_chunk_data, bytes_emr, timestamp, virtual_engine))
            # 确保任务立即开始执行
            await asyncio.sleep(0)
            bytes_len = len(bytes_emr) + len(grpc_metadata)
            await asyncio.sleep(bytes_len / self.bandwidth)
            # 然后发送张量分块
            byte_data = grpc_intermediate_tensors
            chunk_id = 0
            start = 0
            end = -1
            while end < len(byte_data):
                # 检查是否有高优先级任务
                if not self.no_high_priority_task.is_set():
                    # 如果有高优先级任务，则释放锁
                    if lock_held:
                        self.execution_lock.release()
                        lock_held = False
                    self.stats['preemptions'] += 1
                    # 等待所有高优先级任务完成
                    await self.no_high_priority_task.wait()
                    await self.execution_lock.acquire()
                    lock_held = True
                # 分块传输
                chunk_size = self.get_adaptivate_chunk_size()
                chunk_size = min(chunk_size, len(byte_data) - start)
                end = start + chunk_size
                chunk_data = byte_data[start:end]
                chunk = comm_pb2.TensorChunk(
                    chunk_id=chunk_id,
                    chunk_data=chunk_data,
                    is_last=end == len(byte_data),
                    virtual_engine=virtual_engine
                )
                tensor_chunk_data = comm_pb2.TensorChunkData(chunk=chunk)
                timestamp = time.time_ns()
                asyncio.create_task(self.push_intermediate_tensors_by_chunk_unary_wapper(stub, tensor_chunk_data, chunk_data, timestamp, virtual_engine))    
                # 确保任务立即开始执行
                await asyncio.sleep(0)
                await asyncio.sleep(chunk_size / self.bandwidth)
                chunk_id += 1
                start = end
        except asyncio.CancelledError:
            # 处理任务取消的情况
            print("任务被取消")
        except Exception as e:
            print(f'Async transmit error: {e}')
            traceback.print_exc()
            self.stats['errors'] += 1
        finally:
            if lock_held and self.execution_lock.locked():
                self.execution_lock.release()

    async def _do_async_transmit_by_total(self, bytes_emr, grpc_intermediate_tensors, grpc_metadata, virtual_engine, next_server):
        try:
            if self.preset_next_server != next_server:
                self._establish_conn_with_next_server(next_server)
                self.preset_next_server = next_server
            if not self.bandwidth_ready.is_set():
                await self.bandwidth_ready.wait()
            grpc_metadata=json.dumps(grpc_metadata).encode('utf-8')
            grpc_request_data = comm_pb2.GrpcRequestData(
                execute_model_request=bytes_emr,
                intermediate_tensors=grpc_intermediate_tensors,
                grpc_metadata=grpc_metadata,
                virtual_engine=virtual_engine
            )
            stub = comm_pb2_grpc.CommServiceStub(self.channel_to_next_server)
            timestamp = time.time_ns()
            asyncio.create_task(self.push_intermediate_tensors_wapper(stub, grpc_request_data, grpc_intermediate_tensors, timestamp, virtual_engine))
            # 确保任务立即开始执行
            await asyncio.sleep(0)
            bytes_len = len(bytes_emr) + len(grpc_intermediate_tensors) + len(grpc_metadata)
            await asyncio.sleep(bytes_len / self.bandwidth)
            
        except Exception as e:
            print(f'Async transmit error: {e}')
            traceback.print_exc()
            self.stats['errors'] += 1

    async def async_transmit_total(self, request_stage, bytes_emr, grpc_intermediate_tensors, grpc_metadata, virtual_engine, next_server):
        try:
            if self.preset_next_server != next_server:
                self._establish_conn_with_next_server(next_server)
                self.preset_next_server = next_server
            grpc_metadata=json.dumps(grpc_metadata).encode('utf-8')
            grpc_request_data = comm_pb2.GrpcRequestData(
                execute_model_request=bytes_emr,
                intermediate_tensors=grpc_intermediate_tensors,
                grpc_metadata=grpc_metadata,
                virtual_engine=virtual_engine
            )
            stub = comm_pb2_grpc.CommServiceStub(self.channel_to_next_server)
            timestamp = time.time_ns()
            resp = await stub.PushIntermediateTensors(grpc_request_data)
            if resp.res!= 1:
                print(f"Total 传输错误: {resp.res}")
            req_stage = "prefill" if request_stage == SequenceStage.PREFILL else "decode"
            await self.time_logger.log_send(grpc_intermediate_tensors, timestamp, req_stage, virtual_engine)
        except Exception as e:
            print(f'Async transmit error: {e}')
            traceback.print_exc()

    def mp_serialize_sampler_outputs(self, pipeline_outputs, virtual_engine):
            bytes_sampler_outputs = msgspec.json.encode(pipeline_outputs)
            return comm_pb2.SamplerOutput(output_data=bytes_sampler_outputs, virtual_engine = virtual_engine)

    async def mp_async_return_results(self, grpc_sampler_outputs, head_server):
        try:
            if self.preset_next_server != head_server:
                self._establish_conn_with_next_server(head_server)
                self.preset_next_server = head_server
            stub = comm_pb2_grpc.CommServiceStub(self.channel_to_next_server)
            await stub.PushSamplerOutput(grpc_sampler_outputs)

        except Exception as e:
            print(f'Async return error: {e}')
            traceback.print_exc()

    async def _async_queue_consumer(self):
        try:
            while True:
                intermediate_tensors_or_sampler_outputs, execute_model_req, grpc_metadata, virtual_engine, next_server, push_type = await self.loop.run_in_executor(
                    None, 
                    self.process_queue.get
                )
                # 分析请求类型
                request_stage = self.get_request_stage(execute_model_req)
                if push_type == 'next':
                    bytes_emr, grpc_intermediate_tensors = self.mp_serialize_intermediate_tensors(intermediate_tensors_or_sampler_outputs,\
                                                                                                execute_model_req)
                    if self.enable_chunk:
                        asyncio.create_task(
                            self.mp_async_transmit_dispatcher(request_stage, bytes_emr, grpc_intermediate_tensors, grpc_metadata, virtual_engine, next_server)
                        )
                    else:
                        asyncio.create_task(
                            self.async_transmit_total(request_stage, bytes_emr, grpc_intermediate_tensors, grpc_metadata, virtual_engine, next_server)
                        )
                    del intermediate_tensors_or_sampler_outputs, grpc_intermediate_tensors

                elif push_type == 'head':
                    grpc_sampler_outputs = self.mp_serialize_sampler_outputs(intermediate_tensors_or_sampler_outputs, virtual_engine)
                    asyncio.create_task(
                        self.mp_async_return_results(grpc_sampler_outputs, next_server)
                    )

        except Exception as e:
            print('Encounter the following exception: {}'.format(e))
            traceback.print_exc()

    async def _bandwidth_monitor(self):
        try:
            # 轮询，直至建立连接
            while self.channel_to_next_server is None:
                await asyncio.sleep(1)
            # exponential moving average factor
            alpha = 0.3
            print("Bandwidth monitor started")
            # 第一次探测不能加锁
            try:
                stub = comm_pb2_grpc.CommServiceStub(self.channel_to_next_server)
                # 预热
                tmp_data = os.urandom(8 * 1024 * 1024)
                await self._probe_unary_wrapper(stub, tmp_data)
                measured_bw = await self._probe_bandwidth(stub)
                if measured_bw is not None:
                    self.bandwidth = measured_bw
                    self.bandwidth_ready.set()
                    print(f"Initialize bandwidth {self.bandwidth/1024/1024*8:.2f} Mbps")
            except Exception as e:
                print(f"Bandwidth probe failed: {e}")
            
            while True:
                await asyncio.sleep(self.bandwidth_update_interval)
                async with self.execution_lock:
                    try:
                        stub = comm_pb2_grpc.CommServiceStub(self.channel_to_next_server)
                        measured_bw = await self._probe_bandwidth(stub)
                        if measured_bw is not None:
                            if self.bandwidth is None:
                                self.bandwidth = measured_bw
                            else:
                                self.bandwidth = alpha * measured_bw + (1 - alpha) * self.bandwidth
                        print(f"Update banwidth {self.bandwidth/1024/1024*8:.2f} Mbps with current_bandwidth {measured_bw/1024/1024*8:.2f} Mbps")               
                    except Exception as e:
                        print(f"Bandwidth probe failed: {e}")
                    
        except asyncio.CancelledError:
            print("Bandwidth monitor cancelled")
        except Exception as e:
            print(f"Bandwidth monitor error: {e}")
            traceback.print_exc()

    async def _probe_unary_wrapper(self, stub, data):
        req = comm_pb2.ProbeData(data=data)
        await stub.Probe(req)

    async def _probe_bandwidth(self, stub):
        small_size = 16 * 1024 * 1024
        large_size = 128 * 1024 * 1024
        if self.bandwidth is not None:
            small_size = 0.1 * self.bandwidth
            large_size = self.bandwidth
        small_payload = os.urandom(int(small_size))
        large_payload = os.urandom(int(large_size))
        t1_start = time.time()
        await self._probe_unary_wrapper(stub, small_payload)
        t1_end = time.time()
        t_small = t1_end - t1_start
        t2_start = time.time()
        await self._probe_unary_wrapper(stub, large_payload)
        t2_end = time.time()
        t_large = t2_end - t2_start
        size_diff = len(large_payload) - len(small_payload)
        time_diff = t_large - t_small
        print(f'size_diff {size_diff}')
        print(f't_small {t_small} t_large {t_large} time_diff {time_diff}')
        if time_diff > 0:
            return size_diff / time_diff
        print("ERROR: Fail to measure bandwidth")
        return None

    def mp_deliver_loop(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        
        # 初始化调度器相关的队列和锁
        self.high_priority_queue = asyncio.Queue()
        self.low_priority_queue = asyncio.Queue()
        self.execution_lock = asyncio.Lock()
        self.no_high_priority_task = asyncio.Event()
        self.no_high_priority_task.set()
        self.bandwidth_ready = asyncio.Event()
        self.bandwidth_ready.clear()
        
        consumer_task = self.loop.create_task(self._async_queue_consumer())
        # 添加调度器和监控任务
        scheduler_task = self.loop.create_task(self._task_scheduler())
        monitor_task = self.loop.create_task(self._task_monitor())
        bandwidth_monitor_task = self.loop.create_task(self._bandwidth_monitor())
        
        try:
            self.loop.run_forever()
        except KeyboardInterrupt:
            pass
        finally:
            # 取消所有任务并关闭事件循环
            consumer_task.cancel()
            scheduler_task.cancel()
            monitor_task.cancel()
            bandwidth_monitor_task.cancel()
            self.loop.close()

    def run(self):
        self.mp_deliver_loop()
    
    def get_adaptivate_chunk_size(self):
        # 暂时使用fixed chunk size
        return self.chunk_size
    
    def get_request_stage(self, execute_model_req: ExecuteModelRequest):
        stage = None
        for seq_group in execute_model_req.seq_group_metadata_list:
            if isinstance(seq_group, SequenceGroupMetadata):
                for seq_id, seq_data in seq_group.seq_data.items():
                    if seq_data.get_num_computed_tokens()!= 0:
                        stage = SequenceStage.DECODE
                    else:
                        stage = SequenceStage.PREFILL
                    break
            if stage is not None:
                return stage
        return SequenceStage.DECODE


class MolinkMultiprocessingDistributedExecutor(MultiprocessingDistributedExecutor):
    
    def __init__(
        self,
        vllm_config: VllmConfig,
    ) -> None:
        self.vllm_config = vllm_config
        self.pipeline_config = vllm_config.pipeline_config
        self.parallel_config = vllm_config.parallel_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.scheduler_config = vllm_config.scheduler_config
        self.device_config = vllm_config.device_config
        self.speculative_config = vllm_config.speculative_config
        self.prompt_adapter_config = vllm_config.prompt_adapter_config
        self.observability_config = vllm_config.observability_config

        self.parallel_worker_tasks: Optional[Union[Any, Awaitable[Any]]] = None
        self.dht_node = None
        self.pipeline_manager = None
        self.comm_handler = None
        self.grpc_server = None
        self.preset_next_server = None
        self.channel_to_next_server = None
        self.preset_server_list = []
        self.stub_list = []
        self.use_dht = False
        self.max_batch_num = 10

        self._init_executor()

    def _init_executor(self) -> None:
        # Create the parallel GPU workers.

        # for testing
        world_size = self.parallel_config.tensor_parallel_size
        tensor_parallel_size = self.parallel_config.tensor_parallel_size

        # Set multiprocessing envs that are common to V0 and V1
        set_multiprocessing_worker_envs(self.parallel_config)

        # Multiprocessing-based executor does not support multi-node setting.
        # Since it only works for single node, we can use the loopback address
        # 127.0.0.1 for communication.
        distributed_init_method = get_distributed_init_method(
            "127.0.0.1", get_open_port())

        self.workers: List[ProcessWorkerWrapper] = []
        # This is the list of workers that are rank 0 of each TP group EXCEPT
        # global rank 0. These are the workers that will broadcast to the
        # rest of the workers.
        self.tp_driver_workers: List[ProcessWorkerWrapper] = []
        # This is the list of workers that are not drivers and not the first
        # worker in a TP group. These are the workers that will be
        # broadcasted to.
        self.non_driver_workers: List[ProcessWorkerWrapper] = []

        if world_size == 1:
            self.worker_monitor = None
        else:
            result_handler = ResultHandler()
            for rank in range(1, world_size):
                worker = ProcessWorkerWrapper(result_handler,
                                              MolinkWorkerWrapperBase,
                                              self.vllm_config, rank)
                self.workers.append(worker)
                if rank % tensor_parallel_size == 0:
                    self.tp_driver_workers.append(worker)
                else:
                    self.non_driver_workers.append(worker)

            self.worker_monitor = WorkerMonitor(self.workers, result_handler)
            result_handler.start()
            self.worker_monitor.start()

        # Set up signal handlers to shutdown the executor cleanly
        # sometimes gc does not work well

        self.driver_worker = MolinkWorkerWrapperBase(self.vllm_config, 0)

        all_kwargs = []
        distributed_init_method = get_distributed_init_method(
            get_ip(), get_open_port())
        self.vllm_config.parallel_config.distributed_executor_backend = 'mp'
        for i in range(world_size):
            local_rank = i
            rank = i
            kwargs = dict(
                vllm_config=self.vllm_config,
                local_rank=local_rank,
                rank=rank,
                distributed_init_method=distributed_init_method,
                is_driver_worker=(not self.parallel_config)
                or (rank % self.parallel_config.tensor_parallel_size == 0),
            )
            all_kwargs.append(kwargs)
        
        _is_first_rank = self.pipeline_config._is_first_rank
        _is_last_rank = self.pipeline_config._is_last_rank
        self._run_workers("init_worker", all_kwargs)
        self._run_workers("init_device", _is_first_rank, _is_last_rank)
        self._run_workers("load_model",
                          max_concurrent_workers=self.parallel_config.
                          max_parallel_loading_workers)
        self.driver_exec_model = make_async(self.driver_worker.execute_model)
        self.pp_lock: Optional[asyncio.Lock] = None

        initial_peer = self.pipeline_config.initial_peer
        model_name = self.vllm_config.model_config.model
        start_layer = self.pipeline_config.serving_layers[0]
        end_layer = self.pipeline_config.serving_layers[1]



        self.comm_handler = CommService(self.max_batch_num, self)
        self.grpc_server = aio.server(futures.ThreadPoolExecutor(max_workers=10),
                                            options=[
                                                ('grpc.max_send_message_length', 200 * 1024 * 1024),  # 200MB
                                                ('grpc.max_receive_message_length', 200 * 1024 * 1024)  # 200MB
                                            ])
        comm_pb2_grpc.add_CommServiceServicer_to_server(self.comm_handler, self.grpc_server)

        self.use_dht = P.USE_DHT
        if self.use_dht:
            self.dht_node = DHTNode(initial_peer, model_name, start_layer, end_layer)
            self.pipeline_manager = PipelineManager(self.dht_node)
            port = self.dht_node.node_info.grpc_port
            self.grpc_port = port
            self.ip = self.dht_node.ip

            grpc_info = f'{self.dht_node.ip}:{self.dht_node.node_info.grpc_port}'
            dht_info = f'{self.dht_node.ip}:{self.dht_node.node_info.dht_port}'

            print("DISTRIBUTED SERVICE INFO: MoLink gRPC server works at {}, ".format(grpc_info))
            print("DISTRIBUTED SERVICE INFO: MoLink DHT server works at {}".format(dht_info))
            print("DISTRIBUTED SERVICE INFO: If this is the first node of the swarm, you can copy the DHT INFO as the initial peer of following nodes")

        else:
            port = find_unbind_port(50051, 'tcp')
            self.grpc_port = port
            node_ip = extract_ip()
            self.ip = node_ip
            grpc_info = f'{self.ip}:{self.grpc_port}'
            print("DISTRIBUTED SERVICE INFO: MoLink gRPC server works at {}, ".format(grpc_info))
            print("DISTRIBUTED SERVICE INFO: If this is the first node of the swarm, you can copy the GRPC INFO as the initial peer of following nodes")
            
            if initial_peer is not None and initial_peer != '': 
                stub = comm_pb2_grpc.CommServiceStub(aio.insecure_channel(initial_peer))
                node_info = comm_pb2.NodeInfo(
                    ip = f'{self.ip}:{self.grpc_port}',
                    start_layer = start_layer,
                    end_layer = end_layer,
                )
                asyncio.create_task(stub_join_pipeline(stub, node_info))
            else:
                # this is the head node
                self.comm_handler.node_pool.append({'ip':f'{self.ip}:{self.grpc_port}', 'start_layer':start_layer, 'end_layer':end_layer})
                self.comm_handler.node_info_dict.update({f'{self.ip}:{self.grpc_port}' : start_layer})

        self.grpc_server.add_insecure_port('[::]:{}'.format(port))
        asyncio.create_task(self._start_grpc_server())
        self.mp_deliver = MultiprocessingDeliver(self.pipeline_config.enable_chunked_transmission)
        self.mp_deliver.start()
        
    async def _start_grpc_server(self):
        try:

            await self.grpc_server.start()
            await self.grpc_server.wait_for_termination()

        except asyncio.CancelledError:
            await self.grpc_server.stop(grace=5)

    def create_stubs(self, server_list):
        self.preset_server_list = server_list
        self.stub_list = [comm_pb2_grpc.CommServiceStub(aio.insecure_channel(server)) for server in server_list]


    async def execute_model_async(
            self,
            execute_model_req: ExecuteModelRequest) -> List[SamplerOutput]:
        try:

            if self.parallel_worker_tasks is None:
                # Start model execution loop running in the parallel workers
                self.parallel_worker_tasks = asyncio.create_task(
                    self._start_worker_execution_loop())
                
        except Exception as e:
            print('Encounter the following exception: {}'.format(e))
            traceback.print_exc()

        # Only the driver worker returns the sampling results.
        return await self._driver_execute_model_async(execute_model_req)

    async def _driver_execute_model_async(
        self,
        execute_model_req: Optional[ExecuteModelRequest] = None,
    ) -> List[SamplerOutput]:
        try:
            # bypass the empty execution
            if execute_model_req is None:
                return

            if self.pp_lock is None:
                # This locks each pipeline parallel stage so multiple virtual
                # engines can't execute on the same stage at the same time
                # We create the locks here to avoid creating them in the constructor
                # which uses a different asyncio loop.
                self.pp_lock = asyncio.Lock()

            if not P.IN_AUTODL:
                if self.use_dht:
                    grpc_metadata = self.pipeline_manager.pipeline_info
                else:
                    node_info_dict = self.comm_handler.node_info_dict.copy()
                    grpc_metadata = get_grpc_metadata(f'{self.ip}:{self.grpc_port}', node_info_dict)
                if len(grpc_metadata) <= 0:
                    server_list_raw = []
                else:
                    server_list_raw = grpc_metadata.get('server_list')
                # pop the head server
                server_list = server_list_raw[1:]
            
            else:
                grpc_metadata = {}
                server_list = P.AUTODL_SERVER_IP_MAP

            tasks = [
                asyncio.create_task(self.executing_head_server(execute_model_req, grpc_metadata))
            ]

            build_stub_list = len(self.preset_server_list) != len(server_list)
            for i in range(len(self.preset_server_list)):
                if self.preset_server_list[i] != server_list[i]:
                    build_stub_list = True
                    break

            if build_stub_list:
                self.create_stubs(server_list)

            virtual_engine = execute_model_req.virtual_engine

            trigger_request = comm_pb2.GrpcTriggerRequest(virtual_engine = virtual_engine)

            for pp_rank, stub in enumerate(self.stub_list,
                                                    start=1):
                tasks.append(
                    asyncio.create_task(call_stub(stub, trigger_request)))
                
            results = await self.comm_handler.output_queue[virtual_engine].get()

            return results
        
        except Exception as e:
            print('Encounter the following exception: {}'.format(e))
            traceback.print_exc()
    
    async def executing_head_server(
        self, 
        execute_model_req: Optional[ExecuteModelRequest] = None, 
        grpc_metadata: Optional[dict] = None
    ):
        try:
            virtual_engine = execute_model_req.virtual_engine

            async with self.pp_lock:
                outputs = await self.driver_exec_model(execute_model_req)
            
            if not P.IN_AUTODL:
                server_list = grpc_metadata.get('server_list', []) if grpc_metadata else []
                if len(server_list) <= 1:
                    self.comm_handler.output_queue[virtual_engine].put_nowait(outputs)
                    return

                next_server = server_list[1]

            else:
                # if we are in autoDL environment, the next grpc server address should be 
                # mapped to localhost:38000, since no direct connection is allowed
                next_server = 'localhost:38000'

            intermediate_tensors = outputs[0]

            intermediate_tensors_cpu = {k: v.to('cpu') for k, v in intermediate_tensors.items()}

            # data serializetion and transmission will be handled in another process
            # thus this process would be overlapped with the valuable computation

            execute_model_req.async_callback = None
            self.mp_deliver.process_queue.put_nowait((intermediate_tensors_cpu, execute_model_req, grpc_metadata, \
                                                     virtual_engine, next_server, 'next'))

        except Exception as e:
            print(f'Exception in executing_head_server: {e}')
            traceback.print_exc()

    async def stop_remote_worker_execution_loop_async(self) -> None:
        """Releases parallel workers from model loop."""
        return

async def call_stub(stub, trigger_request):
    return await stub.ExecutingWorkerStep(trigger_request)

async def stub_join_pipeline(stub, node_info):
    return await stub.JoinPipeline(node_info)

def get_grpc_metadata(head_ip, node_info_dict: dict):
    sorted_ips = [ip for ip, _ in sorted(node_info_dict.items(), key=lambda item: item[1])]

    pipeline_info = {}
    pipeline_info.update({'head' : head_ip})
    pipeline_info.update({'server_list' : sorted_ips})
    return pipeline_info
