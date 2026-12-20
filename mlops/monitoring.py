"""In-process prediction counters, recent cancellation rate, latency percentiles."""
from collections import deque
import numpy as np
class Monitoring:
    def __init__(self):
        self.total_predictions=0;self.total_errors=0;self.flags=deque(maxlen=100);self.latencies=[]
    def prediction(self,ms,flag=None):
        self.total_predictions+=1;self.latencies.append(float(ms))
        if flag is not None:self.flags.append(int(flag))
    def error(self):self.total_errors+=1
    def snapshot(self):
        lat=self.latencies
        return {'total_predictions':self.total_predictions,'total_errors':self.total_errors,'flag_share_last_100':(sum(self.flags)/len(self.flags)) if self.flags else 0.0,'P50_ms':float(np.percentile(lat,50)) if lat else 0,'P95_ms':float(np.percentile(lat,95)) if lat else 0,'P99_ms':float(np.percentile(lat,99)) if lat else 0}
metrics=Monitoring()
