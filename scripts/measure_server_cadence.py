"""Measure public server scheduling, distinct physics updates, and cognition.

Slow sockets use small send/receive buffers so the test exercises backpressure.
The heavy scenario injects 80 ms into each *real* ancestral inference interval.
"""
from __future__ import annotations
import argparse
import json
import socket
import threading
import time
from pathlib import Path
import numpy as np
import torch
from mochi.terrarium.server import TerrariumServer
from mochi.terrarium.session import TerrariumSession


def measure(session, scenario, seconds):
    session.reset_world(); session.set_paused(True)
    samples=[]
    original_step=session.step_physics
    original_cognition=session.step_cognition
    def record(dt):
        start=time.perf_counter()
        result=original_step(dt)
        samples.append((start,session.simulation_time,session.habitat.tick))
        return result
    def heavy():
        time.sleep(.08)
        return original_cognition()
    session.step_physics=record
    if scenario=='cognition_heavy':session.step_cognition=heavy
    server=TerrariumServer(session,port=0);sockets=[];reading=None;stop_reader=threading.Event()
    server.start()
    try:
        count=12 if scenario=='12_slow_clients' else 1 if scenario=='reading_client' else 0
        for _ in range(count):
            sock=socket.socket();sock.settimeout(.2)
            if scenario=='12_slow_clients':sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1024)
            sock.connect(('127.0.0.1',server.port));sockets.append(sock)
        until=time.monotonic()+2
        while len(server._clients)<count and time.monotonic()<until:time.sleep(.005)
        if scenario=='12_slow_clients':
            with server._clients_lock:
                for sock in server._clients:sock.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,1024)
        if scenario=='reading_client':
            def read():
                while not stop_reader.is_set():
                    try:
                        if not sockets[0].recv(65536):return
                    except socket.timeout:continue
                    except OSError:return
            reading=threading.Thread(target=read);reading.start()
        with server._session_lock:
            start=time.perf_counter();session.set_paused(False)
        time.sleep(seconds)
        with server._session_lock:
            session.set_paused(True);end=time.perf_counter()
            sim=session.simulation_time;cognition=session.habitat.tick
        intervals=np.diff([row[0] for row in samples])
        return {
            'scenario':scenario,'real_seconds':round(end-start,6),
            'simulation_seconds':round(sim,6),'simulation_real_ratio':round(sim/(end-start),6),
            'unique_authoritative_physics_updates':len(samples),'cognition_ticks':cognition,
            'mean_tick_start_ms':round(float(np.mean(intervals))*1000,6),
            'p95_tick_start_ms':round(float(np.percentile(intervals,95))*1000,6),
            'max_tick_start_ms':round(float(np.max(intervals))*1000,6),
            'connected_consumers_at_end':len(server._clients),
            'samples': [{'index':i,'start_seconds':round(t-start,6),'simulation_seconds':round(sim,6),'cognitive_tick':tick}
                        for i,(t,sim,tick) in enumerate(samples)],
        }
    finally:
        stop_reader.set()
        for sock in sockets:sock.close()
        if reading:reading.join(1)
        server.stop()
        session.step_physics=original_step;session.step_cognition=original_cognition


def main():
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=12)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    torch.set_num_threads(4)
    session=TerrariumSession(seed=42)
    results=[]
    for scenario in ('no_client','reading_client','12_slow_clients','cognition_heavy'):
        result=measure(session,scenario,args.seconds);results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({'torch_threads':torch.get_num_threads(), 'torch':torch.__version__,
                                     'tick_rate':20,'speed':1,'heavy_injected_ms':80,'measurements':results},indent=2)+'\n')


if __name__=='__main__':main()
