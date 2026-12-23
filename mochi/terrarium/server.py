"""Local TCP transport: bounded output and a single interactive caretaker."""
from __future__ import annotations

from collections import deque
import json
import math
import socket
import threading
import time
from typing import Optional

from mochi.terrarium.session import TerrariumSession

MAX_COMMAND_BYTES = 16 * 1024
MAX_ACK_FRAMES = 32
SOCKET_TIMEOUT = .5


class _Client:
    """One socket writer, bounded reliable ACKs and one supersedable snapshot."""
    def __init__(self, sock, on_disconnect):
        self.sock = sock
        self.on_disconnect = on_disconnect
        self.condition = threading.Condition()
        self.acks = deque()
        self.snapshot = None
        self.closed = False
        self.writer = threading.Thread(target=self._write, daemon=True, name='TerrariumWriter')

    def enqueue(self, frame: bytes, *, snapshot=False):
        overflow = False
        with self.condition:
            if self.closed:
                return False
            if snapshot:
                self.snapshot = frame
            elif len(self.acks) >= MAX_ACK_FRAMES:
                overflow = True
            else:
                self.acks.append(frame)
            self.condition.notify()
        if overflow:
            self.on_disconnect(self.sock)
            return False
        return True

    def close(self):
        with self.condition:
            self.closed = True
            self.acks.clear()
            self.snapshot = None
            self.condition.notify_all()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()

    def _write(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.closed or self.acks or self.snapshot is not None)
                    if self.closed:
                        return
                    if self.acks:
                        frame = self.acks.popleft()
                    else:
                        frame, self.snapshot = self.snapshot, None
                # Sole write site. A timeout can follow a partial write: close rather
                # than append another frame to the truncated JSON document.
                self.sock.sendall(frame)
        except OSError:
            self.on_disconnect(self.sock)


class TerrariumServer:
    """Threaded server; first active connection owns commands, others spectate.

    A spectator can take ownership by sending a command after the owner leaves.
    Owner disconnect releases grab/touch/point even with spectators connected.
    """
    def __init__(self, session: TerrariumSession, host='127.0.0.1', port=8765, base_tick_rate=20.):
        if not math.isfinite(base_tick_rate) or base_tick_rate <= 0:
            raise ValueError('Tick rate must be finite and positive')
        self.session, self.host, self.port, self.base_tick_rate = session, host, port, base_tick_rate
        self._running = False
        self._server_socket: Optional[socket.socket] = None
        self._clients = {}
        self._clients_lock = threading.Lock()
        self._session_lock = threading.Lock()
        self._owner = None
        self._sim_thread = self._accept_thread = None

    @property
    def is_running(self):
        return self._running

    def start(self):
        if self._running:
            return
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((self.host, self.port))
            listener.listen(16)
            listener.settimeout(.5)
        except OSError:
            listener.close()
            raise
        self._server_socket = listener
        self.port = listener.getsockname()[1]
        self._running = True
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True, name='TerrariumAcceptLoop')
        self._sim_thread = threading.Thread(target=self._simulation_loop, daemon=True, name='TerrariumSimLoop')
        self._accept_thread.start()
        self._sim_thread.start()

    def stop(self):
        self._running = False
        if self._server_socket:
            self._server_socket.close()
        with self._clients_lock:
            sockets = list(self._clients)
        for sock in sockets:
            self._disconnect_client(sock)
        for thread in (self._sim_thread, self._accept_thread):
            if thread and thread.is_alive():
                thread.join(timeout=2.)

    def _claim_owner(self, sock):
        # Caller holds session lock; sequence counters belong to one connection.
        self._owner = sock
        self.session.last_applied_player_seq = 0
        self.session.habitat.last_applied_player_seq = 0
        # A new caretaker owns a fresh sequence namespace.
        self.session._last_say_ack = None

    def _accept_loop(self):
        while self._running:
            try:
                sock, _ = self._server_socket.accept()
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                # Set once, before either socket thread starts. Writers never alter it.
                sock.settimeout(SOCKET_TIMEOUT)
                client = _Client(sock, self._disconnect_client)
                with self._clients_lock:
                    self._clients[sock] = client
                with self._session_lock:
                    with self._clients_lock:
                        admitted = self._running and sock in self._clients
                    if not admitted:
                        self._disconnect_client_without_owner(sock)
                        continue
                    if self._owner is None:
                        self._claim_owner(sock)
                    state = self.session.get_world_state()
                    client.enqueue((state.to_json()+'\n').encode('utf-8'), snapshot=True)
                client.writer.start()
                threading.Thread(target=self._client_handler, args=(sock,), daemon=True, name='TerrariumReader').start()
            except socket.timeout:
                continue
            except OSError:
                break

    def _disconnect_client(self, sock):
        with self._clients_lock:
            client = self._clients.pop(sock, None)
        if client is None:
            return
        client.close()
        with self._session_lock:
            if self._owner is sock:
                self.session.clear_caretaker_interactions()
                self._owner = None

    def _disconnect_client_without_owner(self, sock):
        # Admission failed before ownership; caller already holds session lock.
        with self._clients_lock:
            client = self._clients.pop(sock, None)
        if client is not None:
            client.close()

    def _client_handler(self, sock):
        raw_buffer = bytearray()
        try:
            while self._running:
                try:
                    data = sock.recv(4096)
                except socket.timeout:
                    continue
                if not data:
                    break
                raw_buffer.extend(data)
                while b'\n' in raw_buffer:
                    frame, raw_buffer = raw_buffer.split(b'\n', 1)
                    if len(frame) > MAX_COMMAND_BYTES:
                        return
                    line = frame.decode('utf-8').strip()
                    if line:
                        self._handle_client_message(sock, line)
                if len(raw_buffer) > MAX_COMMAND_BYTES:
                    return
        except (OSError, UnicodeDecodeError):
            pass
        finally:
            self._disconnect_client(sock)

    def _handle_client_message(self, sock, line):
        command = None
        try:
            command = json.loads(line)
            if not isinstance(command, dict):
                raise ValueError('Command must be a JSON object')
            with self._session_lock:
                with self._clients_lock:
                    if sock not in self._clients:
                        return
                if self._owner is None:
                    self._claim_owner(sock)
                if self._owner is not sock:
                    result = {'type':'player_ack', 'status':'error', 'message':'Read-only spectator; caretaker connection owns commands'}
                    if isinstance(command.get('command'), str):
                        result['command'] = command['command']
                    seq_val = command.get('player_seq')
                    if isinstance(seq_val, int) and not isinstance(seq_val, bool) and seq_val > 0:
                        result['player_seq'] = seq_val
                    state = None
                else:
                    result = self.session.dispatch_command(command)
                    if isinstance(result, dict):
                        seq_val = command.get('player_seq')
                        if isinstance(seq_val, int) and not isinstance(seq_val, bool) and seq_val > 0:
                            result['player_seq'] = seq_val
                    cmd_name = command.get('command')
                    structural = cmd_name in {
                        'pause','resume','step','reset_world','load_world','spawn_object','spawn_entity','move_object','say','pair_mochlings','hand_feed','rename_mochling','archive_mochling','restore_mochling',
                        'place_bramble',
                        'set_memory_enabled','guide_to_nest',
                        'set_body_state','restore_body_baseline','set_steering','preview_control_lab','capture_experiment_snapshot','restore_experiment_snapshot'
                    } or (self.session.is_paused and cmd_name in {
                        'begin_grab','move_grabbed','end_grab','move_hand','move_pointer',
                        'point_at','point','touch_mochling','touch','release_touch'
                    })
                    state = self.session.get_world_state() if structural else None
                if state is not None:
                    # Enqueue while still holding the state lock: an older simulation
                    # snapshot cannot race and replace a newer command snapshot.
                    self.broadcast(state.to_json()+'\n')
            # Structural commands still receive their ACK, including failed mutations.
            if result is not None:
                self._send_to_client(sock, json.dumps(result)+'\n')
        except Exception as err:
            err_ack = {'type':'player_ack','status':'error','message':str(err)}
            if isinstance(command, dict):
                if isinstance(command.get('command'), str):
                    err_ack['command'] = command['command']
                seq_val = command.get('player_seq')
                if isinstance(seq_val, int) and not isinstance(seq_val, bool) and seq_val > 0:
                    err_ack['player_seq'] = seq_val
            self._send_to_client(sock, json.dumps(err_ack)+'\n')

    def _simulation_loop(self):
        period = 1./self.base_tick_rate
        deadline = time.perf_counter()
        while self._running:
            with self._session_lock:
                state = None if self.session.is_paused else self.session.step_physics(dt=period)
                if state is not None:
                    self.broadcast(state.to_json()+'\n')
            deadline += period
            now = time.perf_counter()
            # Synchronous cognition can overrun. Do not burst stale wall frames to catch
            # up: preserve simulated integration, and disclose wall-time slowdown.
            if deadline < now:
                deadline = now
            time.sleep(max(0., deadline-time.perf_counter()))

    def _send_to_client(self, sock, message):
        with self._clients_lock:
            client = self._clients.get(sock)
        return client.enqueue(message.encode('utf-8')) if client is not None else False

    def broadcast(self, message):
        frame = message.encode('utf-8')
        with self._clients_lock:
            clients = list(self._clients.values())
        for client in clients:
            client.enqueue(frame, snapshot=True)
