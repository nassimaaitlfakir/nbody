import os
import socket
import time
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import math
from urllib.parse import quote
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:3000")
POLL_MS = int(os.getenv("POLL_MS", "1000"))
STEP_DELAY_MS = int(os.getenv("STEP_DELAY_MS", "40"))
METRICS_PORT = int(os.getenv("METRICS_PORT", "9100"))
NAME = os.getenv("WORKER_NAME", socket.gethostname())

INTERACTIONS = os.getenv("INTERACTIONS", "0").lower() in (
    "1",
    "true",
    "oui",
)

LANG = "python"


def sleep_ms(milliseconds):
    time.sleep(milliseconds / 1000)

def call(method, path, body=None):
    data = None
    headers = {}

    if body is not None:
        data = json.dumps(body).encode("utf-8")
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

        return {
            "status": status,
            "body": None,
        }
def r5(value):
    return math.floor(value * 100000 + 0.5) / 100000


def step(galaxy, state, others):
    dt = galaxy["dt"]
    eps = galaxy["eps"]

    pos = state["pos"]
    vel = state["vel"]
    mass = state["mass"]

    n = len(mass)
    eps_squared = eps * eps

    new_pos = [0.0] * (n * 3)
    new_vel = [0.0] * (n * 3)

    for i in range(n):
        xi = pos[3 * i]
        yi = pos[3 * i + 1]
        zi = pos[3 * i + 2]

        ax = 0.0
        ay = 0.0
        az = 0.0

        for j in range(n):
            if j == i:
                continue

            dx = pos[3 * j] - xi
            dy = pos[3 * j + 1] - yi
            dz = pos[3 * j + 2] - zi

            distance_squared = (
                dx * dx + dy * dy + dz * dz + eps_squared
            )

            factor = mass[j] / (
                distance_squared * math.sqrt(distance_squared)
            )

            ax += factor * dx
            ay += factor * dy
            az += factor * dz

        for other in others:
            dx = other["com"][0] - xi
            dy = other["com"][1] - yi
            dz = other["com"][2] - zi

            distance_squared = dx * dx + dy * dy + dz * dz + 1

            factor = other["mass"] / (
                distance_squared * math.sqrt(distance_squared)
            )

            ax += factor * dx
            ay += factor * dy
            az += factor * dz

        vx = vel[3 * i] + ax * dt
        vy = vel[3 * i + 1] + ay * dt
        vz = vel[3 * i + 2] + az * dt

        new_vel[3 * i] = r5(vx)
        new_vel[3 * i + 1] = r5(vy)
        new_vel[3 * i + 2] = r5(vz)

        new_pos[3 * i] = r5(xi + vx * dt)
        new_pos[3 * i + 1] = r5(yi + vy * dt)
        new_pos[3 * i + 2] = r5(zi + vz * dt)

    return {
        "step": state["step"] + 1,
        "t": r5(state["t"] + dt),
        "pos": new_pos,
        "vel": new_vel,
        "mass": mass,
    }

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
        raise RuntimeError(
            f"interactions → {response['status']}"
        )

    added = 0

    for interaction in response["body"]:
        state["pos"].extend(interaction["pos"])
        state["vel"].extend(interaction["vel"])
        state["mass"].extend(interaction["mass"])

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
        "pos": state["pos"],
        "vel": state["vel"],
    }

    if with_mass:
        body["mass"] = state["mass"]

    return call(
        "PUT",
        f"/api/galaxies/{galaxy_id}/state",
        body,
    )

stopping = False


def request_stop(signum, frame):
    global stopping

    print(
        "arrêt demandé : fin du pas en cours",
        flush=True,
    )

    stopping = True


signal.signal(signal.SIGTERM, request_stop)
signal.signal(signal.SIGINT, request_stop)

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
            f"({error}) ; le worker continue sans métriques",
            flush=True,
        )
        return None

    thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )
    thread.start()

    return server

def simulate(galaxy, state):
    print(
        f"galaxie {galaxy['id']} adoptée au pas "
        f"{state['step']} / {galaxy['steps']} "
        f"({len(state['mass'])} corps)",
        flush=True,
    )

    mass_changed = False

    while not stopping and state["step"] < galaxy["steps"]:
        added = apply_interactions(galaxy, state)

        if added is None:
            print(
                f"galaxie {galaxy['id']} perdue "
                "(en pause, supprimée ou reprise)",
                flush=True,
            )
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

        started_at = time.perf_counter()
        state = step(galaxy, state, others)

        elapsed_ms = (time.perf_counter() - started_at) * 1000
        ms = math.floor(elapsed_ms * 10 + 0.5) / 10

        observe(ms / 1000)

        sleep_ms(STEP_DELAY_MS)

        response = put_state(
            galaxy["id"],
            state,
            ms,
            mass_changed,
        )

        if response["status"] in (404, 409):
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

    if stopping:
        response = call(
            "POST",
            f"/api/galaxies/{galaxy['id']}/release",
            {"worker": NAME},
        )

        if response["status"] == 204:
            print(
                f"galaxie {galaxy['id']} rendue "
                f"au pas {state['step']}",
                flush=True,
            )
        else:
            print(
                f"libération de la galaxie {galaxy['id']} : "
                f"HTTP {response['status']}",
                flush=True,
            )
    else:
        print(
            f"galaxie {galaxy['id']} terminée",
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
                {
                    "worker": NAME,
                    "lang": LANG,
                },
            )

            if claim["status"] == 204:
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
            print(
                f"erreur du worker ({error}), "
                f"nouvel essai dans {POLL_MS} ms",
                flush=True,
            )

            sleep_ms(POLL_MS)

        finally:
            set_busy(0)


if __name__ == "__main__":
    metrics_server = start_metrics_server()

    try:
        loop()
    finally:
        if metrics_server is not None:
            metrics_server.shutdown()
            metrics_server.server_close()

if __name__ == "__main__":
    metrics_server = start_metrics_server()

    try:
        loop()
    finally:
        if metrics_server is not None:
            metrics_server.shutdown()
            metrics_server.server_close()
