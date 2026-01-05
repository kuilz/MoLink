import os
import time
import hashlib
import csv
from datetime import datetime
from asyncio import Lock

class TensorLogger:
    def __init__(self, ip: str):
        self.ip = ip.replace('.', '_')
        self.log_dir = "logs"
        self._ensure_log_dir()
        self._write_lock = Lock()
        
    def _ensure_log_dir(self):
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
            
    def _get_log_filename(self, is_send: bool) -> str:
        date_str = datetime.now().strftime("%Y%m%d")
        prefix = "send" if is_send else "recv"
        return os.path.join(self.log_dir, f"{prefix}_{self.ip}_{date_str}.csv")
    
    async def log_tensor_timing(self, data: bytes, is_send: bool, timestamp: int = None, req_stage: str = None, batch_index: int = 0):
        if timestamp is None:
            timestamp = time.time_ns()
        if req_stage is None:
            req_stage = 'unknown'    
        hash_value = hashlib.sha256(data).hexdigest()
        hash_value = f"{batch_index}_{hash_value}"
        total_size = len(data)
        filename = self._get_log_filename(is_send)
        async with self._write_lock:
            with open(filename, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([hash_value, req_stage, total_size, timestamp])
                
    async def log_send(self, data: bytes, timestamp: int = None, req_stage: str = None, batch_index: int = 0):
        await self.log_tensor_timing(data, True, timestamp, req_stage, batch_index)
        
    async def log_receive(self, data: bytes, timestamp: int = None, req_stage: str = None, batch_index: int = 0):
        await self.log_tensor_timing(data, False, timestamp, req_stage, batch_index)
