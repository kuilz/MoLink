import msgspec
import json
import io
import torch
import asyncio
import traceback
from grpc import aio
from vllm.distributed import get_pp_group
from .utils import decoding_execute_model_req, decoding_sampler_outputs
from vllm.sequence import IntermediateTensors
from molink.comm.proto import comm_pb2, comm_pb2_grpc
import molink.distributed.parallel_state as P
import sys
from molink.dht.dht import extract_ip
from molink.utils.logger import TensorLogger
import time

class CommService(comm_pb2_grpc.CommService):

    def __init__(self, pipeline_size: int, executor):
        self.bind_executor = executor
        self.input_queue = [asyncio.Queue() for _ in range(pipeline_size)]
        self.output_queue = [asyncio.Queue() for _ in range(pipeline_size)]
        self.pp_lock = asyncio.Lock()
        self.node_pool = []
        self.node_info_dict = {}
        self.buffer_metadata = [dict() for _ in range(pipeline_size)]
        self.buffer_tensors = [list() for _ in range(pipeline_size)]
        self.buffer_chunk_num = [0 for _ in range(pipeline_size)]
        self.time_logger = TensorLogger(extract_ip())

    async def JoinPipeline(self, request: comm_pb2.NodeInfo, context: aio.ServicerContext):
        try:
            node_ip = request.ip
            start_layer = request.start_layer
            end_layer = request.end_layer
            self.node_pool.append({'ip':node_ip, 'start_layer':start_layer, 'end_layer':end_layer})
            self.node_info_dict.update({node_ip : start_layer})
            return comm_pb2.GrpcResponseData(res = 1)
        
        except Exception as e:
            print('Encounter the following exception: {}'.format(e))
            traceback.print_exc()

    async def Probe(self, request: comm_pb2.ProbeData, context: aio.ServicerContext):
        return comm_pb2.GrpcResponseData(res=1)

    async def PushIntermediateTensors(self, request: comm_pb2.GrpcRequestData, context: aio.ServicerContext):
        try:
            timestamp = time.time_ns()
            execute_model_req = request.execute_model_request
            intermediate_tensors = request.intermediate_tensors
            grpc_metadata = request.grpc_metadata
            virtual_engine = request.virtual_engine
            execute_model_req = msgspec.json.decode(execute_model_req)
            execute_model_req = decoding_execute_model_req(execute_model_req)

            grpc_metadata = json.loads(grpc_metadata.decode('utf-8'))
            self.input_queue[virtual_engine].put_nowait((execute_model_req, intermediate_tensors, grpc_metadata))
            await self.time_logger.log_receive(data=intermediate_tensors, timestamp=timestamp, batch_index=virtual_engine)
            return comm_pb2.GrpcResponseData(res = 1)

        except Exception as e:
            print('Encounter the following exception: {}'.format(e))
            traceback.print_exc()

    async def PushIntermediateTensorsByChunk(self, request_iterator, context: aio.ServicerContext):
        try:
            # 缓存全部数据
            buffer = {
                'metadata': None,
                'tensors': list()
            }
            
            async for request in request_iterator:
                try:
                    if request.HasField('metadata'):
                        # 处理元数据
                        metadata = request.metadata
                        buffer['metadata'] = {
                            'execute_model_req': msgspec.json.decode(metadata.execute_model_request),
                            'grpc_metadata': json.loads(metadata.grpc_metadata.decode('utf-8')),
                            'virtual_engine': metadata.virtual_engine
                        }
                        buffer['metadata']['execute_model_req'] = decoding_execute_model_req(
                            buffer['metadata']['execute_model_req']
                        )
                    else:
                        # 处理张量分块
                        chunk = request.chunk
                        while len(buffer['tensors']) <= chunk.chunk_id:
                            buffer['tensors'].append(None)
                        buffer['tensors'][chunk.chunk_id] = chunk.chunk_data
                        if chunk.is_last:
                            complete_bytes = b''.join(buffer['tensors'])
                            self.input_queue[buffer['metadata']['virtual_engine']].put_nowait((
                                buffer['metadata']['execute_model_req'],
                                complete_bytes,
                                buffer['metadata']['grpc_metadata']
                            ))

                    yield comm_pb2.GrpcResponseData(res=1)
                    
                except Exception as e:
                    print(f'Error processing chunk: {e}')
                    yield comm_pb2.GrpcResponseData(res=0)
                    
        except Exception as e:
            print('Encounter the following exception: {}'.format(e))
            traceback.print_exc()

    async def PushIntermediateTensorsByChunkUnary(self, request: comm_pb2.TensorChunkData, context: aio.ServicerContext):
        complete_bytes = None
        virtual_engine = None
        try:
            metadata = None
            chunk = None
            timestamp = time.time_ns()
            if request.HasField('metadata'):
                # 处理元数据
                metadata = request.metadata
                virtual_engine = metadata.virtual_engine
                self.buffer_metadata[virtual_engine] = {
                    'execute_model_req': msgspec.json.decode(metadata.execute_model_request),
                    'grpc_metadata': json.loads(metadata.grpc_metadata.decode('utf-8')),
                    'virtual_engine': virtual_engine
                }
                self.buffer_metadata[virtual_engine]['execute_model_req'] = decoding_execute_model_req(
                    self.buffer_metadata[virtual_engine]['execute_model_req']
                )
            else:
                # 处理张量分块
                chunk = request.chunk
                virtual_engine = chunk.virtual_engine
                while len(self.buffer_tensors[virtual_engine]) <= chunk.chunk_id:
                    self.buffer_tensors[virtual_engine].append(None)
                self.buffer_tensors[virtual_engine][chunk.chunk_id] = chunk.chunk_data
                if chunk.is_last:
                    self.buffer_chunk_num[virtual_engine] = chunk.chunk_id + 1
            # 收到元数据 and 收到最后一块 and 收到所有块
            if self.buffer_metadata[virtual_engine] and self.buffer_chunk_num[virtual_engine] != 0 and all(self.buffer_tensors[virtual_engine]):
                complete_bytes = b''.join(self.buffer_tensors[virtual_engine])
                self.input_queue[virtual_engine].put_nowait((
                    self.buffer_metadata[virtual_engine]['execute_model_req'],
                    complete_bytes,
                    self.buffer_metadata[virtual_engine]['grpc_metadata']
                ))
                # 清理缓存
                self.buffer_metadata[virtual_engine] = {}
                self.buffer_tensors[virtual_engine] = []
                self.buffer_chunk_num[virtual_engine] = 0
            if metadata:
                await self.time_logger.log_receive(data=metadata.execute_model_request, timestamp=timestamp, batch_index=metadata.virtual_engine)
            else:
                await self.time_logger.log_receive(data=chunk.chunk_data, timestamp=timestamp, batch_index=chunk.virtual_engine)
            return comm_pb2.GrpcResponseData(res=1)
        except Exception as e:
            print('Encounter the following exception: {}'.format(e))
            traceback.print_exc()
            # 尽可能不要影响后续请求
            self.buffer_metadata[virtual_engine] = {}
            self.buffer_tensors[virtual_engine] = []
            self.buffer_chunk_num[virtual_engine] = 0
            return comm_pb2.GrpcResponseData(res=0)
            
    async def PushSamplerOutput(self, result: comm_pb2.SamplerOutput, context: aio.ServicerContext):
        try:
            virtual_engine = result.virtual_engine
            outputs = msgspec.json.decode(result.output_data)
            outputs = [decoding_sampler_outputs(outputs)]
            self.output_queue[virtual_engine].put_nowait(outputs)
            return comm_pb2.GrpcResponseData(res = 1)
        
        except Exception as e:
            print('Encounter the following exception: {}'.format(e))
            traceback.print_exc()


    async def ExecutingWorkerStep(self, request: comm_pb2.GrpcTriggerRequest, context: aio.ServicerContext):

        try:
            virtual_engine = request.virtual_engine
            execute_model_req, intermediate_tensors, grpc_metadata = await self.input_queue[virtual_engine].get()

            # 将张量反序列化操作提交到线程池
            def process_tensors(intermediate_tensors):
                temp = IntermediateTensors(tensors={})
                temp.tensors = torch.load(io.BytesIO(intermediate_tensors), map_location='cuda')
                return temp
            
            intermediate_tensors = await asyncio.to_thread(process_tensors, intermediate_tensors)

            if self.bind_executor.parallel_worker_tasks is None:
                # Start model execution loop running in the parallel workers
                self.bind_executor.parallel_worker_tasks = asyncio.create_task(
                    self.bind_executor._start_worker_execution_loop())

            async with self.pp_lock:
                pipeline_outputs = await self.bind_executor.driver_exec_model(execute_model_req, intermediate_tensors)

                
            pipeline_outputs = pipeline_outputs[0]
            
            can_push = not get_pp_group().is_last_rank

            if not can_push and get_pp_group().is_first_rank:
                return comm_pb2.GrpcResponseData(res = 0)

            if can_push:
                if not P.IN_AUTODL:
                    server_list = grpc_metadata.get('server_list')

                    idx_self = 0
                    this_ip = f'{self.bind_executor.ip}:{self.bind_executor.grpc_port}'
                    for server in server_list:
                        if server == this_ip:
                            break
                        idx_self += 1

                    # there's no next server
                    if len(server_list) <= idx_self + 1:
                        return
                    # ip : grpc_port
                    next_server = server_list[idx_self + 1]
                
                else:
                    # if we are in autoDL environment, the grpc server address should be 
                    # mapped to localhost:38000, since no direct connection is allowed
                    next_server = 'localhost:38000'

                intermediate_tensors_cpu = {k: v.to('cpu') for k, v in pipeline_outputs.items()}
                self.bind_executor.mp_deliver.process_queue.put_nowait((intermediate_tensors_cpu, execute_model_req, grpc_metadata, \
                                            virtual_engine, next_server, 'next'))
                return comm_pb2.GrpcResponseData(res = 1)
            
            # the last server in the pipeline
            # push the result to the head server 
            # pipeline_outpus should be type of SamplerOutput

            if not P.IN_AUTODL:
                head_server = grpc_metadata.get('head')
            else :
                head_server = 'localhost:38000'
            self.bind_executor.mp_deliver.process_queue.put_nowait((pipeline_outputs, execute_model_req, grpc_metadata, \
                            virtual_engine, head_server, 'head'))
            
            return comm_pb2.GrpcResponseData(res = 1)
        
        except Exception as e:
            print('Encounter the following exception: {}'.format(e))
            traceback.print_exc()
