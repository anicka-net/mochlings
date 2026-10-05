"""Bounded framing, single-writer races, and explicit connection ownership."""
import json
import socket
import threading
import time
from types import SimpleNamespace

from mochi.terrarium.habitat import TerrariumHabitat
from mochi.terrarium.server import TerrariumServer, _Client, MAX_ACK_FRAMES, MAX_COMMAND_BYTES, SOCKET_TIMEOUT
from mochi.terrarium.session import TerrariumSession


class Session:
    def __init__(self):
        self.habitat=TerrariumHabitat(seed=42)
        self.is_paused=True
        self.last_applied_player_seq=0
    dispatch_command=TerrariumSession.dispatch_command
    clear_caretaker_interactions=TerrariumSession.clear_caretaker_interactions
    def get_world_state(self):
        return SimpleNamespace(to_json=lambda: json.dumps({'tick':self.habitat.tick}))


def wait_for(predicate, timeout=2):
    until=time.monotonic()+timeout
    while time.monotonic()<until:
        if predicate(): return
        time.sleep(.005)
    assert predicate()


class SplitSocket:
    def __init__(self, blocked=False):
        self.output=bytearray();self.active=0;self.max_active=0
        self.started=threading.Event();self.release=threading.Event()
        if not blocked:self.release.set()
    def sendall(self, frame):
        self.active+=1;self.max_active=max(self.active,self.max_active);self.started.set()
        self.release.wait(2)
        for part in (frame[:3],frame[3:]):
            self.output.extend(part);time.sleep(.0001)
        self.active-=1
    def shutdown(self, *_):self.release.set()
    def close(self):self.release.set()


def test_ack_broadcast_race_has_one_complete_frame_writer():
    server=TerrariumServer(Session())
    sock=SplitSocket();conn=_Client(sock,server._disconnect_client)
    server._clients[sock]=conn;conn.writer.start()
    barrier=threading.Barrier(3)
    def ack():
        barrier.wait()
        for i in range(20):assert server._send_to_client(sock,json.dumps({'ack':i})+'\n')
    def snapshot():
        barrier.wait()
        for i in range(20):server.broadcast(json.dumps({'snapshot':i})+'\n')
    threads=[threading.Thread(target=ack),threading.Thread(target=snapshot)]
    for t in threads:t.start()
    barrier.wait()
    for t in threads:t.join()
    wait_for(lambda: sock.output.count(b'\n')>=21)
    frames=[json.loads(line) for line in sock.output.splitlines()]
    assert sorted(f['ack'] for f in frames if 'ack' in f)==list(range(20))
    assert sock.max_active==1
    server._disconnect_client(sock);conn.writer.join(1)


def test_many_blocked_writers_do_not_hold_broadcast_and_snapshots_are_bounded():
    server=TerrariumServer(Session());connections=[]
    for _ in range(12):
        sock=SplitSocket(blocked=True);conn=_Client(sock,server._disconnect_client)
        server._clients[sock]=conn;connections.append(conn);conn.writer.start()
    server.broadcast('{"snapshot":0}\n')
    for conn in connections:assert conn.sock.started.wait(1)
    begin=time.perf_counter()
    for i in range(100):server.broadcast(json.dumps({'snapshot':i})+'\n')
    assert time.perf_counter()-begin<.05
    for conn in connections:
        assert json.loads(conn.snapshot)=={'snapshot':99}
        assert not conn.acks
    for sock in list(server._clients):server._disconnect_client(sock)
    for conn in connections:conn.writer.join(1)


def test_ack_overflow_disconnects_and_does_not_grow_queue():
    server=TerrariumServer(Session());sock=SplitSocket();conn=_Client(sock,server._disconnect_client)
    server._clients[sock]=conn
    for _ in range(MAX_ACK_FRAMES):assert server._send_to_client(sock,'{}\n')
    assert not server._send_to_client(sock,'{}\n')
    assert conn.closed and sock not in server._clients and not conn.acks
    server._handle_client_message(sock,'{"command":"begin_grab","entity_id":"red_berry","player_seq":1}')
    assert server.session.habitat.held_entity_id is None and server._owner is None


def test_partial_send_timeout_disconnects_instead_of_appending_next_frame():
    class TimeoutSocket(SplitSocket):
        def sendall(self,frame):
            self.output.extend(frame[:3]);raise socket.timeout()
    server=TerrariumServer(Session());sock=TimeoutSocket();conn=_Client(sock,server._disconnect_client)
    server._clients[sock]=conn
    conn.enqueue(b'{"first":1}\n');conn.enqueue(b'{"second":2}\n');conn.writer.start()
    conn.writer.join(1)
    assert conn.closed and sock.output==b'{"f'


def test_owner_disconnect_with_spectator_and_reconnect_sequence_reset():
    s=Session();server=TerrariumServer(s,port=0);server.start()
    a=b=None
    try:
        a=socket.create_connection(('127.0.0.1',server.port));a.settimeout(1);a.recv(65536)
        b=socket.create_connection(('127.0.0.1',server.port));b.settimeout(1);b.recv(65536)
        a.sendall(b'{"command":"begin_grab","entity_id":"red_berry","player_seq":12}\n')
        wait_for(lambda:s.habitat.held_entity_id=='red_berry')
        position=s.habitat.entities['red_berry'].position
        b.sendall(b'{"command":"move_grabbed","entity_id":"red_berry","x":2,"y":2,"player_seq":13}\n')
        response=b.recv(65536)
        # A structural broadcast can precede the spectator's own ACK.
        while b'Read-only spectator' not in response:response+=b.recv(65536)
        assert s.habitat.entities['red_berry'].position==position
        with server._clients_lock:assert all(sock.gettimeout()==SOCKET_TIMEOUT for sock in server._clients)
        a.close();a=None
        wait_for(lambda:s.habitat.held_entity_id is None)
        b.sendall(b'{"command":"begin_grab","entity_id":"yellow_rock","player_seq":1}\n')
        wait_for(lambda:s.habitat.held_entity_id=='yellow_rock')
        assert s.last_applied_player_seq==1
    finally:
        if a:a.close()
        if b:b.close()
        server.stop()


def test_unterminated_or_oversized_command_disconnects():
    for suffix in (b'',b'\n'):
        server=TerrariumServer(Session(),port=0);server.start()
        c=socket.create_connection(('127.0.0.1',server.port));c.settimeout(1);c.recv(65536)
        try:
            c.sendall(b'x'*(MAX_COMMAND_BYTES+1)+suffix)
            assert c.recv(1)==b''
            wait_for(lambda:not server._clients)
        finally:c.close();server.stop()
