"""Localhost TCP server communicating simulation state and commands for Project Mochi terrarium."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import threading
import time
from typing import Any, Dict, List, Optional, Set

from mochi.terrarium.session import TerrariumSession


class TerrariumServer:
    """Threaded TCP server serving the Terrarium protocol over localhost."""

    def __init__(
        self,
        session: TerrariumSession,
        host: str = "127.0.0.1",
        port: int = 8765,
        base_tick_rate: float = 20.0,
    ) -> None:
        self.session = session
        self.host = host
        self.port = port
        self.base_tick_rate = base_tick_rate  # ticks per second

        self._running: bool = False
        self._server_socket: Optional[socket.socket] = None
        self._clients: Set[socket.socket] = set()
        self._clients_lock = threading.Lock()
        self._session_lock = threading.Lock()

        self._sim_thread: Optional[threading.Thread] = None
        self._accept_thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        """Start server socket listener and background simulation loop."""
        if self._running:
            return

        self._running = True
        self._server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_socket.bind((self.host, self.port))
        self._server_socket.listen(5)
        self._server_socket.settimeout(0.5)

        # Start client accept thread
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True, name="TerrariumAcceptLoop")
        self._accept_thread.start()

        # Start simulation loop thread
        self._sim_thread = threading.Thread(target=self._simulation_loop, daemon=True, name="TerrariumSimLoop")
        self._sim_thread.start()

    def stop(self) -> None:
        """Gracefully shut down listener, clients, and background threads."""
        self._running = False

        if self._server_socket:
            try:
                self._server_socket.close()
            except Exception:
                pass
            self._server_socket = None

        with self._clients_lock:
            for client in list(self._clients):
                try:
                    client.shutdown(socket.SHUT_RDWR)
                    client.close()
                except Exception:
                    pass
            self._clients.clear()

        if self._sim_thread and self._sim_thread.is_alive():
            self._sim_thread.join(timeout=1.0)
        if self._accept_thread and self._accept_thread.is_alive():
            self._accept_thread.join(timeout=1.0)

    def _accept_loop(self) -> None:
        """Continuously accept incoming client connections."""
        while self._running:
            try:
                if not self._server_socket:
                    break
                client_sock, addr = self._server_socket.accept()
                client_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                with self._clients_lock:
                    self._clients.add(client_sock)

                # Send initial state immediately
                with self._session_lock:
                    state = self.session.get_world_state()
                self._send_to_client(client_sock, state.to_json() + "\n")

                # Spawn handler thread for client
                handler = threading.Thread(
                    target=self._client_handler,
                    args=(client_sock,),
                    daemon=True,
                    name=f"ClientHandler-{addr}",
                )
                handler.start()
            except socket.timeout:
                continue
            except OSError:
                break
            except Exception:
                break

    def _client_handler(self, client_sock: socket.socket) -> None:
        """Read and dispatch newline-delimited JSON commands from a client."""
        client_sock.settimeout(1.0)
        raw_buffer = bytearray()
        while self._running:
            try:
                data = client_sock.recv(4096)
                if not data:
                    break
                raw_buffer.extend(data)
                while b"\n" in raw_buffer:
                    line_bytes, raw_buffer = raw_buffer.split(b"\n", 1)
                    line_str = line_bytes.decode("utf-8", errors="replace").strip()
                    if not line_str:
                        continue
                    self._handle_client_message(client_sock, line_str)
            except socket.timeout:
                continue
            except OSError:
                break
            except Exception:
                break

        # Cleanup client
        with self._clients_lock:
            self._clients.discard(client_sock)
        try:
            client_sock.close()
        except Exception:
            pass

        with self._session_lock:
            if not self._clients:
                self.session.clear_caretaker_interactions()

    def _handle_client_message(self, client_sock: socket.socket, line: str) -> None:
        """Parse command, execute on session, send ack to client, and broadcast only structural state updates."""
        try:
            cmd_data = json.loads(line)
            cmd_type = cmd_data.get("command", "")
            with self._session_lock:
                result = self.session.dispatch_command(cmd_data)
                should_broadcast = cmd_type in {
                    "pause",
                    "resume",
                    "step",
                    "reset_world",
                    "load_world",
                    "spawn_object",
                    "move_object",
                    "say",
                } or (self.session.is_paused and cmd_type in {"begin_grab", "end_grab", "point_at", "touch_mochling"})
                state = self.session.get_world_state() if should_broadcast else None

            # If structural state changed, broadcast state; otherwise send ack directly to client
            if state is not None:
                self.broadcast(state.to_json() + "\n")
            elif result is not None:
                self._send_to_client(client_sock, json.dumps(result) + "\n")
        except Exception as err:
            error_response = json.dumps({"status": "error", "message": str(err)}) + "\n"
            self._send_to_client(client_sock, error_response)

    def _simulation_loop(self) -> None:
        """Drive periodic simulation steps and broadcast world state."""
        while self._running:
            step_start = time.perf_counter()

            if not self.session.is_paused:
                with self._session_lock:
                    effective_dt = 1.0 / max(0.1, self.base_tick_rate)
                    state = self.session.step_physics(dt=effective_dt)
                self.broadcast(state.to_json() + "\n")

            # Calculate sleep duration based on base tick rate
            target_period = 1.0 / max(0.1, self.base_tick_rate)
            elapsed = time.perf_counter() - step_start
            sleep_time = max(0.005, target_period - elapsed)

            if self.session.is_paused:
                # Sleep briefly when paused
                time.sleep(0.05)
            else:
                time.sleep(sleep_time)

    def _send_to_client(self, client_sock: socket.socket, message: str) -> bool:
        """Send message string to a single client socket."""
        try:
            client_sock.sendall(message.encode("utf-8"))
            return True
        except Exception:
            return False

    def broadcast(self, message: str) -> None:
        """Broadcast message to all connected clients without blocking the simulation thread."""
        msg_bytes = message.encode("utf-8")
        dead_clients = []
        with self._clients_lock:
            for client in list(self._clients):
                try:
                    client.settimeout(0.02)
                    client.sendall(msg_bytes)
                except (socket.timeout, BlockingIOError):
                    # Slow consumer: drop frame to keep physics loop real-time
                    pass
                except Exception:
                    dead_clients.append(client)

            for dead in dead_clients:
                self._clients.discard(dead)
                try:
                    dead.close()
                except Exception:
                    pass
