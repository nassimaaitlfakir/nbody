import json
import math
import os
import signal
import socket
import threading
import time

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
from numba import njit


# Configuration

GATEWAY_URL = os.getenv(
    "GATEWAY_URL", "http://localhost:3000"
).rstrip("/")

POLL_MS = int(os.getenv("POLL_MS", "1000"))
STEP_DELAY_MS = int(os.getenv("STEP_DELAY_MS", "40"))
METRICS_PORT = int(os.getenv("METRICS_PORT", "9100"))
NAME = os.getenv("WORKER_NAME", socket.gethostname())

INTERACTIONS = os.getenv("INTERACTIONS", "0").lower() in (
    "1", "true", "oui"
)

LANG = "python"
stopping = False


def sleep_ms(milliseconds):
    time.sleep(milliseconds / 1000)


def request_stop(signum, frame):
    global stopping
    print("arrêt demandé : fin du pas en cours", flush=True)
    stopping = True


# Communication HTTP

def call(method, path, body=None):
    data = None
    headers = {}

    if body is not None:
        data = json.dumps(body, allow_nan=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = Request(
        url=f"{GATEWAY_URL}{path}",
        data=data,
        headers=headers,
        method=method,
    )

    try:
        with urlopen(request, timeout=10) as response:
            response_body = None

            if response.status == 200:
                response_body = json.load(response)

            return {
                "status": response.status,
                "body": response_body,
            }

    except HTTPError as error:
        status = error.code
        error.close()
        return {"status": status, "body": None}


# Calcul physique compilé

@njit(cache=True)
def r5(value):
    scaled = value * 100000.0
    lower = math.floor(scaled)

    # Arrondi vers +inf en cas d'égalité, comme Math.round.
    if scaled - lower >= 0.5:
        lower += 1

    return lower / 100000.0


@njit(cache=True, nogil=True, fastmath=False)
def calculate_step(pos, vel, mass, dt, eps, other_centers, other_masses):
    n = len(mass)
    eps_squared = eps * eps

    new_pos = np.empty(n * 3, dtype=np.float64)
    new_vel = np.empty(n * 3, dtype=np.float64)

    for i in range(n):
        offset = 3 * i

        xi = pos[offset]
        yi = pos[offset + 1]
        zi = pos[offset + 2]

        ax = 0.0
        ay = 0.0
        az = 0.0

        for j in range(n):
            if j == i:
                continue

            other_offset = 3 * j

            dx = pos[other_offset] - xi
            dy = pos[other_offset + 1] - yi
            dz = pos[other_offset + 2] - zi

            distance_squared = (
                dx * dx + dy * dy + dz * dz + eps_squared
            )

            factor = mass[j] / (
                distance_squared * math.sqrt(distance_squared)
            )

            ax += factor * dx
            ay += factor * dy
            az += factor * dz

        for j in range(len(other_masses)):
            dx = other_centers[j, 0] - xi
            dy = other_centers[j, 1] - yi
            dz = other_centers[j, 2] - zi

            distance_squared = dx * dx + dy * dy + dz * dz + 1.0

            factor = other_masses[j] / (
                distance_squared * math.sqrt(distance_squared)
            )

            ax += factor * dx
            ay += factor * dy
            az += factor * dz

        vx = vel[offset] + ax * dt
        vy = vel[offset + 1] + ay * dt
        vz = vel[offset + 2] + az * dt

        new_vel[offset] = r5(vx)
        new_vel[offset + 1] = r5(vy)
        new_vel[offset + 2] = r5(vz)

        # Les positions utilisent les vitesses avant leur arrondi.
        new_pos[offset] = r5(xi + vx * dt)
        new_pos[offset + 1] = r5(yi + vy * dt)
        new_pos[offset + 2] = r5(zi + vz * dt)

    return new_pos, new_vel


def prepare_state(state):
    return {
        "step": state["step"],
        "t": state["t"],
        "pos": np.asarray(state["pos"], dtype=np.float64),
        "vel": np.asarray(state["vel"], dtype=np.float64),
        "mass": np.asarray(state["mass"], dtype=np.float64),
    }


def warm_up():
    print("préparation du calcul Numba...", flush=True)

    calculate_step(
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.ones(1, dtype=np.float64),
        0.03,
        0.2,
        np.empty((0, 3), dtype=np.float64),
        np.empty(0, dtype=np.float64),
    )

    print("calcul Numba prêt", flush=True)


# Interactions et publication des états

def apply_interactions(galaxy, state):
    worker_name = quote(NAME, safe="")

    response = call(
        "GET",
        f"/api/galaxies/{galaxy['id']}/interactions"
        f"?worker={worker_name}",
    )

    if response["status"] in (404, 409):
        return None

    if response["status"] != 200:
        raise RuntimeError(f"interactions → {response['status']}")

    added = 0

    for interaction in response["body"]:
        for key in ("pos", "vel", "mass"):
            state[key] = np.concatenate((
                state[key],
                np.asarray(interaction[key], dtype=np.float64),
            ))

        count = len(interaction["mass"])
        added += count

        print(
            f"galaxie {galaxy['id']} : "
            f"interaction {interaction['type']} "
            f"(+{count} corps, {len(state['mass'])} en tout)",
            flush=True,
        )

    return added


def put_state(galaxy_id, state, ms, with_mass):
    body = {
        "worker": NAME,
        "lang": LANG,
        "ms": ms,
        "step": state["step"],
        "t": state["t"],
        "pos": state["pos"].tolist(),
        "vel": state["vel"].tolist(),
    }

    if with_mass:
        body["mass"] = state["mass"].tolist()

    return call(
        "PUT",
        f"/api/galaxies/{galaxy_id}/state",
        body,
    )


# Métriques Prometheus

BUCKETS = [0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30]

metrics_lock = threading.Lock()

metrics_state = {
    "steps": 0,
    "busy": 0,
    "sum": 0.0,
    "count": 0,
    "buckets": [0] * len(BUCKETS),
}


def observe(seconds):
    with metrics_lock:
        metrics_state["steps"] += 1
        metrics_state["sum"] += seconds
        metrics_state["count"] += 1

        for index, limit in enumerate(BUCKETS):
            if seconds <= limit:
                metrics_state["buckets"][index] += 1


def set_busy(value):
    with metrics_lock:
        metrics_state["busy"] = value


def metrics_text():
    label = f'lang="{LANG}"'

    with metrics_lock:
        steps = metrics_state["steps"]
        busy = metrics_state["busy"]
        total = metrics_state["sum"]
        count = metrics_state["count"]
        buckets = metrics_state["buckets"].copy()

    lines = [
        "# HELP nbody_worker_steps_total Pas calculés",
        "# TYPE nbody_worker_steps_total counter",
        f"nbody_worker_steps_total{{{label}}} {steps}",
        "# HELP nbody_worker_busy 1 si occupé, 0 sinon",
        "# TYPE nbody_worker_busy gauge",
        f"nbody_worker_busy{{{label}}} {busy}",
        "# HELP nbody_worker_step_seconds Durée de calcul d'un pas",
        "# TYPE nbody_worker_step_seconds histogram",
    ]

    for limit, bucket_count in zip(BUCKETS, buckets):
        lines.append(
            f'nbody_worker_step_seconds_bucket'
            f'{{{label},le="{limit}"}} {bucket_count}'
        )

    lines.extend([
        f'nbody_worker_step_seconds_bucket'
        f'{{{label},le="+Inf"}} {count}',
        f"nbody_worker_step_seconds_sum{{{label}}} {total}",
        f"nbody_worker_step_seconds_count{{{label}}} {count}",
    ])

    return "\n".join(lines) + "\n"


class MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/metrics":
            self.send_error(404)
            return

        content = metrics_text().encode("utf-8")

        self.send_response(200)
        self.send_header(
            "Content-Type",
            "text/plain; version=0.0.4; charset=utf-8",
        )
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format, *args):
        pass


def start_metrics_server():
    try:
        server = ThreadingHTTPServer(
            ("0.0.0.0", METRICS_PORT),
            MetricsHandler,
        )
        server.daemon_threads = True

    except OSError as error:
        print(
            f"métriques : port {METRICS_PORT} indisponible "
            f"({error}) ; poursuite sans métriques",
            flush=True,
        )
        return None

    threading.Thread(
        target=server.serve_forever,
        daemon=True,
    ).start()

    return server


# Simulation et arrêt propre

def release_galaxy(galaxy_id):
    response = call(
        "POST",
        f"/api/galaxies/{galaxy_id}/release",
        {"worker": NAME},
    )

    print(
        f"libération de la galaxie {galaxy_id} : "
        f"HTTP {response['status']}",
        flush=True,
    )


def simulate(galaxy, raw_state):
    state = prepare_state(raw_state)
    mass_changed = False
    owns_galaxy = True

    print(
        f"galaxie {galaxy['id']} adoptée au pas "
        f"{state['step']} / {galaxy['steps']} "
        f"({len(state['mass'])} corps)",
        flush=True,
    )

    try:
        while not stopping and state["step"] < galaxy["steps"]:
            added = apply_interactions(galaxy, state)

            if added is None:
                owns_galaxy = False
                print(f"galaxie {galaxy['id']} perdue", flush=True)
                return

            if added > 0:
                mass_changed = True

            others = []

            if INTERACTIONS:
                field = call("GET", "/api/galaxies/field")
                others = [
                    other
                    for other in (field["body"] or [])
                    if other["id"] != galaxy["id"]
                ]

            other_centers = np.asarray(
                [other["com"] for other in others],
                dtype=np.float64,
            ).reshape((-1, 3))

            other_masses = np.asarray(
                [other["mass"] for other in others],
                dtype=np.float64,
            )

            started_at = time.perf_counter()

            new_pos, new_vel = calculate_step(
                state["pos"],
                state["vel"],
                state["mass"],
                float(galaxy["dt"]),
                float(galaxy["eps"]),
                other_centers,
                other_masses,
            )

            state["pos"] = new_pos
            state["vel"] = new_vel
            state["step"] += 1
            state["t"] = r5(state["t"] + galaxy["dt"])

            elapsed_ms = (time.perf_counter() - started_at) * 1000
            ms = math.floor(elapsed_ms * 10 + 0.5) / 10

            observe(ms / 1000)
            sleep_ms(STEP_DELAY_MS)

            response = put_state(
                galaxy["id"], state, ms, mass_changed
            )

            if response["status"] in (404, 409):
                owns_galaxy = False
                print(
                    f"galaxie {galaxy['id']} perdue "
                    f"(HTTP {response['status']})",
                    flush=True,
                )
                return

            if response["status"] != 204:
                raise RuntimeError(
                    f"state → {response['status']}"
                )

            mass_changed = False

            if state["step"] % 100 == 0:
                print(
                    f"galaxie {galaxy['id']} : "
                    f"pas {state['step']} ({ms} ms)",
                    flush=True,
                )

        if not stopping:
            print(f"galaxie {galaxy['id']} terminée", flush=True)

    finally:
        if stopping and owns_galaxy:
            try:
                release_galaxy(galaxy["id"])
            except Exception as error:
                print(
                    f"libération impossible ({error}) ; "
                    "le bail expirera",
                    flush=True,
                )


def loop():
    print(
        f"worker {NAME} ({LANG}) prêt, "
        f"gateway = {GATEWAY_URL}, "
        f"métriques sur :{METRICS_PORT}",
        flush=True,
    )

    while not stopping:
        try:
            claim = call(
                "POST",
                "/api/galaxies/claim",
                {"worker": NAME, "lang": LANG},
            )

            if claim["status"] == 204:
                if not stopping:
                    sleep_ms(POLL_MS)
                continue

            if claim["status"] != 200:
                raise RuntimeError(
                    f"claim → {claim['status']}"
                )

            set_busy(1)
            simulate(
                claim["body"]["galaxy"],
                claim["body"]["state"],
            )

        except Exception as error:
            print(f"erreur du worker : {error}", flush=True)

            if not stopping:
                sleep_ms(POLL_MS)

        finally:
            set_busy(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    warm_up()
    metrics_server = start_metrics_server()

    try:
        loop()
    finally:
        if metrics_server is not None:
            metrics_server.shutdown()
            metrics_server.server_close()