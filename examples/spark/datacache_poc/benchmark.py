# Copyright The Kubeflow Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Benchmark the data cache: Iceberg pull (baseline) against Spark push (write path).

Run from examples/spark/datacache_poc/ so that spark_seaweed.py is importable.

  python benchmark.py generate --rows 1000000
  python benchmark.py run --path pull --rows 1000000 --workers 2 --spark warm --run 1
  python benchmark.py run --path push --rows 1000000 --workers 2 --spark warm --run 1

Each `run` appends one row to results/results.csv (see FIELDS).

Inside the cluster (KUBERNETES_SERVICE_HOST set, see incluster/), the push goes straight
to the cache Service. Outside, it goes through a kubectl port-forward, so on a remote
cluster the data crosses the network twice and push timings are not comparable.
"""

import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.flight as flight
import pyarrow.parquet as pq
from pyspark.sql import functions as F  # noqa: N812
from spark_seaweed import CONF, IMAGE as DEFAULT_SPARK_IMAGE

from kubeflow.common.types import KubernetesBackendConfig
from kubeflow.spark import Driver, Executor, SparkClient
from kubeflow.trainer import CustomTrainer, DataCacheInitializer, Initializer, TrainerClient

NAMESPACE = os.getenv("NAMESPACE", "default")
RESULTS = Path(os.getenv("RESULTS_CSV", "results/results.csv"))
LAYER1_DIR = RESULTS.parent / "layer1"  # data saved once by `prepare`
CACHE_PORT = 50051
IN_CLUSTER = bool(os.getenv("KUBERNETES_SERVICE_HOST"))
SPARK_IMAGE = os.getenv("SPARK_IMAGE", DEFAULT_SPARK_IMAGE)  # registry path on a real cluster
# Sizing knobs, so the same harness runs on a laptop and on a small CI machine.
SPARK_EXECUTORS = int(os.getenv("SPARK_EXECUTORS", "2"))
SPARK_CPU_REQUEST = os.getenv("SPARK_CPU_REQUEST")  # e.g. "250m"; default: one core per pod
TRAINER_CPU = os.getenv("TRAINER_CPU", "1")
TRAINER_MEM = os.getenv("TRAINER_MEM", "2Gi")
SCHEMA = pa.schema([("content", pa.string()), ("label", pa.int64())])
PHRASES = [
    "Terrible quality, broke on day one.",
    "Not great, feels cheap.",
    "It's okay, nothing special.",
    "Good value, works well.",
    "Excellent! Exceeds expectations.",
]
FIELDS = [
    "timestamp_utc",
    "path",
    "raw_rows",
    "enriched_rows",
    "cache_workers",
    "trainer_nodes",
    "spark",
    "run",
    "train_job",
    "session_s",
    "collect_s",
    "write_s",
    "cache_ready_s",
    "time_to_data_s",
    "first_batch_s",
    "read_s",
    "read_rows_per_s",
    "total_s",
    "rows_read",
    "checksum_ok",
    "head_mem_peak_mib",
    "worker_mem_peak_mib",
    "empty_sealed_s", "sealed_s", "load_s", "notes",
]


def raw_path(rows: int) -> str:
    return f"s3a://mlpipeline/bench/raw_{rows}/"


def utc(ts: str) -> float:
    """Kubernetes RFC 3339 timestamp to epoch seconds."""
    return dt.datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def kubectl_json(*args: str) -> dict:
    out = subprocess.run(
        ["kubectl", "-n", NAMESPACE, *args, "-o", "json"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)


def spark_session(memory: str):
    """New Spark Connect session. Sized for 1M+ rows; raise memory for 5M."""
    client = SparkClient(backend_config=KubernetesBackendConfig(namespace=NAMESPACE))
    spark_conf = {**CONF, "spark.sql.shuffle.partitions": "8"}
    if SPARK_CPU_REQUEST:
        spark_conf["spark.kubernetes.driver.request.cores"] = SPARK_CPU_REQUEST
        spark_conf["spark.kubernetes.executor.request.cores"] = SPARK_CPU_REQUEST
    spark = client.connect(
        driver=Driver(image=SPARK_IMAGE, resources={"cpu": "1", "memory": memory}),
        executor=Executor(
            num_instances=SPARK_EXECUTORS, resources_per_executor={"cpu": "1", "memory": memory}
        ),
        spark_conf=spark_conf,
        timeout=600,
    )
    return client, spark


def close_session(client, spark, before: set[str]) -> None:
    spark.stop()
    for s in client.list_sessions():
        if s.name not in before:
            client.delete_session(s.name)


def generate(rows: int, memory: str) -> None:
    """Write deterministic noisy raw reviews; the same input for every run of a size."""
    before = {
        s.name for s in SparkClient(KubernetesBackendConfig(namespace=NAMESPACE)).list_sessions()
    }
    client, spark = spark_session(memory)
    try:
        n = len(PHRASES)
        phrase = F.element_at(
            F.array(*[F.lit(p) for p in PHRASES]), (F.col("id") % n + 1).cast("int")
        )
        text = F.concat(phrase, F.lit(" #"), F.col("id").cast("string"))
        bucket = F.col("id") % 50
        df = spark.range(rows).select(
            F.concat(F.lit("r"), F.col("id").cast("string")).alias("review_id"),
            (F.col("id") % n + 1).cast("int").alias("rating"),
            F.when(bucket < 4, F.concat(F.lit("<p>"), text, F.lit("</p><br/>")))  # HTML noise
            .when(bucket < 6, F.lit(None).cast("string"))  # missing text
            .when(bucket < 8, F.lit("BUY NOW cheap deals http://spam.example.com"))  # spam
            .when(bucket < 9, F.lit("ok"))  # too short
            .otherwise(text)
            .alias("review_text"),
        )
        df.write.mode("overwrite").json(raw_path(rows))
        print("raw rows written:", rows, "to", raw_path(rows))
    finally:
        close_session(client, spark, before)


def enrich(spark, rows: int):
    """Same enrichment as the notebooks."""
    raw = spark.read.json(raw_path(rows))
    return (
        raw.withColumn(
            "content",
            F.trim(F.regexp_replace(F.regexp_replace("review_text", "<[^>]+>", " "), r"\s+", " ")),
        )
        .filter(F.col("content").isNotNull() & (F.length("content") >= 10))
        .filter(~F.lower("content").rlike("http|buy now"))
        .dropDuplicates(["content"])
        .withColumn("label", (F.col("rating") - 1).cast("long"))
        .filter(F.col("label").between(0, 4))
        .select("content", "label")
        .orderBy(F.rand(7))
    )


def read_benchmark():
    """Read this rank's shard from the cache and report rows, checksum and timing.

    Reads only: training a model on 1M+ rows on CPU would measure the model, not the
    data path.
    """
    import json
    import os
    import time

    import pyarrow.compute as pc
    import pyarrow.flight as flight
    import torch.distributed as dist

    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    start = time.time()
    client = flight.connect(f"grpc://{os.getenv('TRAIN_JOB_NAME')}-cache-service:50051")
    info = client.get_flight_info(flight.FlightDescriptor.for_path(str(rank), str(world)))
    rows, label_sum, content_len_sum, first_batch_ts = 0, 0, 0, None
    for ep in info.endpoints:
        for loc in ep.locations:
            for chunk in flight.FlightClient(loc.uri).do_get(ep.ticket):
                batch = chunk.data
                if first_batch_ts is None:
                    first_batch_ts = time.time()
                rows += batch.num_rows
                label_sum += pc.sum(batch.column("label")).as_py() or 0
                content_len_sum += pc.sum(pc.utf8_length(batch.column("content"))).as_py() or 0
    report = {
        "rank": rank,
        "rows": rows,
        "label_sum": label_sum,
        "content_len_sum": content_len_sum,
        "start_ts": start,
        "first_batch_ts": first_batch_ts,
        "end_ts": time.time(),
    }
    print("BENCH " + json.dumps(report), flush=True)
    dist.barrier()
    dist.destroy_process_group()


class MemorySampler(threading.Thread):
    """Samples `kubectl top` for the cache pods. Needs metrics-server; blank without it."""

    def __init__(self, job_name: str):
        super().__init__(daemon=True)
        self.prefix = f"{job_name}-cache-0"
        self.head = self.worker = None
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.wait(2):
            out = subprocess.run(
                ["kubectl", "top", "pod", "-n", NAMESPACE, "--no-headers"],
                capture_output=True,
                text=True,
            ).stdout
            for line in out.splitlines():
                name, _cpu, mem = line.split()[:3]
                if not name.startswith(self.prefix) or not mem.endswith("Mi"):
                    continue
                mib = int(mem[:-2])
                if name == self.prefix:
                    self.head = max(self.head or 0, mib)
                else:
                    self.worker = max(self.worker or 0, mib)


def submit(trainer: TrainerClient, metadata_loc, storage_uri: str, workers: int, nodes: int):
    return trainer.train(
        runtime="torch-distributed-with-cache",
        initializer=Initializer(
            dataset=DataCacheInitializer(
                storage_uri=storage_uri,
                metadata_loc=metadata_loc,
                iam_role="dummy",
                num_data_nodes=workers,
                worker_mem=os.getenv("CACHE_WORKER_MEM", "4Gi"),
                head_mem=os.getenv("CACHE_HEAD_MEM", "4Gi"),
                worker_cpu=os.getenv("CACHE_WORKER_CPU"),
                head_cpu=os.getenv("CACHE_HEAD_CPU"),
            )
        ),
        trainer=CustomTrainer(
            func=read_benchmark,
            num_nodes=nodes,
            resources_per_node={"cpu": TRAINER_CPU, "memory": TRAINER_MEM},
            packages_to_install=["pyarrow==19.0.0"],
        ),
    )


def wait_pod_ready(pod: str, timeout: int = 900) -> None:
    end = time.time() + timeout
    while time.time() < end:
        out = subprocess.run(
            [
                "kubectl",
                "get",
                "pod",
                pod,
                "-n",
                NAMESPACE,
                "-o",
                "jsonpath={.status.containerStatuses[0].ready}",
            ],
            capture_output=True,
            text=True,
        ).stdout
        if out == "true":
            return
        time.sleep(2)
    raise TimeoutError(f"{pod} not ready")


def port_forward(job_name: str) -> tuple[subprocess.Popen, int]:
    """Forward a free local port to the cache head's Flight port.

    A free port avoids silently connecting to a stale port-forward or another
    process already listening on 50051.
    """
    head = f"{job_name}-cache-0"
    wait_pod_ready(head)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        local_port = s.getsockname()[1]
    pf = subprocess.Popen(
        ["kubectl", "port-forward", f"pod/{head}", f"{local_port}:50051", "-n", NAMESPACE],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    # kubectl prints "Forwarding from 127.0.0.1:<port> -> 50051" once it is listening.
    line = pf.stdout.readline()
    if pf.poll() is not None or "Forwarding from" not in line:
        pf.terminate()
        raise RuntimeError(f"port-forward to {head} failed: {line}{pf.stderr.read()}")
    return pf, local_port


def cluster_timings(job_name: str) -> dict:
    """Cache readiness and initializer completion, from Kubernetes object timestamps."""
    lws = kubectl_json("get", "leaderworkerset", f"{job_name}-cache")
    available = next(
        c for c in lws["status"]["conditions"] if c["type"] == "Available" and c["status"] == "True"
    )
    pods = kubectl_json(
        "get",
        "pods",
        "-l",
        f"jobset.sigs.k8s.io/jobset-name={job_name},"
        "jobset.sigs.k8s.io/replicatedjob-name=dataset-initializer",
    )["items"]
    finished = max(
        utc(cs["state"]["terminated"]["finishedAt"])
        for p in pods
        for cs in p["status"]["containerStatuses"]
        if "terminated" in cs["state"]
    )
    return {
        "lws_created": utc(lws["metadata"]["creationTimestamp"]),
        "lws_available": utc(available["lastTransitionTime"]),
        "init_finished": finished,
    }


def bench_reports(trainer: TrainerClient, job_name: str, nodes: int) -> list[dict]:
    reports = []
    for i in range(nodes):
        for line in trainer.get_job_logs(job_name, step=f"node-{i}"):
            if line.startswith("BENCH "):
                reports.append(json.loads(line[len("BENCH ") :]))
    return reports


def run(args) -> None:
    trainer = TrainerClient(backend_config=KubernetesBackendConfig(namespace=NAMESPACE))
    tag = f"r{args.rows}_w{args.workers}_{args.spark}_{args.run}"
    row = dict.fromkeys(FIELDS, "")
    row.update(
        timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        path=args.path,
        raw_rows=args.rows,
        cache_workers=args.workers,
        trainer_nodes=args.nodes,
        spark=args.spark,
        run=args.run,
    )
    notes = []
    job_name, pf, sampler = None, None, None
    spark_client = SparkClient(backend_config=KubernetesBackendConfig(namespace=NAMESPACE))
    before = {s.name for s in spark_client.list_sessions()}

    t0 = time.time()
    client, spark = spark_session(args.memory)
    row["session_s"] = round(time.time() - t0, 2)
    try:
        enriched = enrich(spark, args.rows)
        if args.spark == "warm":
            spark.read.json(raw_path(args.rows)).count()  # warm-up, not timed
        # In "cold" runs the timed write is the session's first real query.

        if args.path == "pull":
            table = f"lake.bench.reviews_{tag}"
            spark.sql("CREATE NAMESPACE IF NOT EXISTS lake.bench")
            start = time.time()
            enriched.writeTo(table).using("iceberg").createOrReplace()
            row["write_s"] = round(time.time() - start, 2)
            # Expected checksum, computed after the timed write.
            agg = enriched.agg(
                F.count("*").alias("n"),
                F.sum("label").alias("l"),
                F.sum(F.length("content")).alias("c"),
            ).collect()[0]
            exp = {"n": agg["n"], "l": agg["l"], "c": agg["c"]}
            metadata_loc = spark.sql(
                f"SELECT file FROM {table}.metadata_log_entries ORDER BY timestamp DESC LIMIT 1"
            ).collect()[0]["file"]
            job_name = submit(
                trainer, metadata_loc, f"cache://bench/reviews_{tag}", args.workers, args.nodes
            )
            sampler = MemorySampler(job_name)
            sampler.start()
        else:
            start = time.time()  # time to data starts at submit for the push path
            job_name = submit(trainer, None, "cache://bench/reviews", args.workers, args.nodes)
            sampler = MemorySampler(job_name)
            sampler.start()
            if IN_CLUSTER:
                wait_pod_ready(f"{job_name}-cache-0")
                endpoint = None  # the TrainJob's cache Service
            else:
                pf, local_port = port_forward(job_name)
                endpoint = f"grpc://localhost:{local_port}"
            t_collect = time.time()
            arrow = enriched.toArrow().cast(SCHEMA)
            row["collect_s"] = round(time.time() - t_collect, 2)
            exp = {
                "n": arrow.num_rows,
                "l": pc.sum(arrow.column("label")).as_py(),
                "c": pc.sum(pc.utf8_length(arrow.column("content"))).as_py(),
            }
            t_push = time.time()
            client.write_to_data_cache(arrow, job_name, endpoint=endpoint)
            row["write_s"] = round(time.time() - t_push, 2)
            notes.append(
                "push from in-cluster client" if IN_CLUSTER else "push through port-forward"
            )
        row["train_job"] = job_name
        row["enriched_rows"] = exp["n"]

        trainer.wait_for_job_status(job_name, timeout=args.timeout)
        k8s = cluster_timings(job_name)
        reports = bench_reports(trainer, job_name, args.nodes)

        first_batch = min(r["first_batch_ts"] for r in reports if r["first_batch_ts"])
        read_end = max(r["end_ts"] for r in reports)
        rows_read = sum(r["rows"] for r in reports)
        row.update(
            cache_ready_s=round(k8s["lws_available"] - k8s["lws_created"], 2),
            time_to_data_s=round(k8s["init_finished"] - start, 2),
            first_batch_s=round(first_batch - k8s["init_finished"], 2),
            read_s=round(read_end - min(r["start_ts"] for r in reports), 2),
            total_s=round(read_end - start, 2),
            rows_read=rows_read,
            checksum_ok=(
                rows_read == exp["n"]
                and sum(r["label_sum"] for r in reports) == exp["l"]
                and sum(r["content_len_sum"] for r in reports) == exp["c"]
            ),
        )
        row["read_rows_per_s"] = round(rows_read / max(row["read_s"], 1e-6))
    except Exception as e:  # record the failure instead of losing the run
        notes.append(f"FAILED: {type(e).__name__}: {e}")
        raise
    finally:
        if sampler:
            sampler.stop.set()
            row["head_mem_peak_mib"] = sampler.head or ""
            row["worker_mem_peak_mib"] = sampler.worker or ""
        row["notes"] = "; ".join(notes)
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        new = not RESULTS.exists()
        with RESULTS.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(json.dumps(row, indent=2, default=str))
        if pf:
            pf.terminate()
        if job_name and not args.keep:
            trainer.delete_job(job_name)
        if args.path == "pull" and not args.keep:
            spark.sql(f"DROP TABLE IF EXISTS lake.bench.reviews_{tag} PURGE")
        close_session(client, spark, before)


CACHE_IMAGE = os.getenv("CACHE_IMAGE", "docker.io/library/data-cache:dev4")
CACHE_S3_ENDPOINT = os.getenv(
    "CACHE_S3_ENDPOINT", "http://seaweedfs-s3.seaweedfs.svc.cluster.local:8333"
)


def _cache_container(name: str, env: dict, cpu: str, mem: str) -> dict:
    probe = {
        "httpGet": {"path": "/ready", "port": 8080},
        "initialDelaySeconds": 5,
        "periodSeconds": 10,
        "timeoutSeconds": 5,
        "failureThreshold": 3,
    }
    return {
        "name": name,
        "image": CACHE_IMAGE,
        "command": [name],
        "args": ["0.0.0.0", "50051"],
        "resources": {"limits": {"cpu": cpu, "memory": mem}, "requests": {"cpu": cpu, "memory": mem}},
        "env": [{"name": k, "value": v} for k, v in env.items()],
        "ports": [{"containerPort": 50051, "name": "grpc"}, {"containerPort": 8080, "name": "health"}],
        "readinessProbe": probe,
    }


def deploy_standalone_cache(
    job_name: str, workers: int, schema: str, table: str, metadata_loc: str | None = None
) -> None:
    """Create the data cache on its own (no TrainJob): ServiceAccount, LeaderWorkerSet, Service.

    Same objects the cache initializer creates. METADATA_LOC is set only for the pull path.
    """
    env = {
        "AWS_ENDPOINT_URL": CACHE_S3_ENDPOINT,
        "AWS_ACCESS_KEY_ID": "any",
        "AWS_SECRET_ACCESS_KEY": "any",
        "AWS_REGION": "us-east-1",
        "AWS_EC2_METADATA_DISABLED": "true",
        "S3_PATH_STYLE_ACCESS": "true",
        "TABLE_NAME": table,
        "SCHEMA_NAME": schema,
    }
    if metadata_loc:
        env["METADATA_LOC"] = metadata_loc
    name = f"{job_name}-cache"
    head_mem = os.getenv("CACHE_HEAD_MEM", "4Gi")
    worker_mem = os.getenv("CACHE_WORKER_MEM", "4Gi")
    head_cpu = os.getenv("CACHE_HEAD_CPU", "1")
    worker_cpu = os.getenv("CACHE_WORKER_CPU", "2")
    items = [
        {"apiVersion": "v1", "kind": "ServiceAccount", "metadata": {"name": name}},
        {
            "apiVersion": "leaderworkerset.x-k8s.io/v1",
            "kind": "LeaderWorkerSet",
            "metadata": {"name": name},
            "spec": {
                "replicas": 1,
                "leaderWorkerTemplate": {
                    "size": workers + 1,  # the head plus the workers
                    "leaderTemplate": {
                        "metadata": {"labels": {"app": f"{name}-head"}},
                        "spec": {
                            "serviceAccountName": name,
                            "containers": [_cache_container("head", env, head_cpu, head_mem)],
                        },
                    },
                    "workerTemplate": {
                        "spec": {
                            "serviceAccountName": name,
                            "containers": [_cache_container("worker", env, worker_cpu, worker_mem)],
                        }
                    },
                },
            },
        },
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": f"{name}-service"},
            "spec": {
                "selector": {"app": f"{name}-head"},
                "ports": [
                    {"name": "grpc", "protocol": "TCP", "port": 50051, "targetPort": 50051},
                    {"name": "health", "protocol": "TCP", "port": 8080, "targetPort": 8080},
                ],
            },
        },
    ]
    subprocess.run(
        ["kubectl", "apply", "-n", NAMESPACE, "-f", "-"],
        input=json.dumps({"apiVersion": "v1", "kind": "List", "items": items}),
        text=True,
        check=True,
        capture_output=True,
    )


def delete_standalone_cache(job_name: str) -> None:
    name = f"{job_name}-cache"
    for kind, obj in (
        ("leaderworkerset", name),
        ("service", f"{name}-service"),
        ("serviceaccount", name),
    ):
        subprocess.run(
            ["kubectl", "delete", kind, obj, "-n", NAMESPACE, "--ignore-not-found"],
            capture_output=True,
        )


def wait_cache_available(job_name: str, timeout: int = 900) -> float:
    """Block until the LeaderWorkerSet is Available; return the wall-clock time it was seen."""
    end = time.time() + timeout
    while time.time() < end:
        lws = kubectl_json("get", "leaderworkerset", f"{job_name}-cache")
        for c in lws.get("status", {}).get("conditions", []):
            if c["type"] == "Available" and c["status"] == "True":
                return time.time()
        time.sleep(1)
    raise TimeoutError(f"{job_name}-cache not Available")


def standalone_cache_ready_s(job_name: str) -> float:
    """LeaderWorkerSet created -> Available, from Kubernetes timestamps (same as cluster_timings)."""
    lws = kubectl_json("get", "leaderworkerset", f"{job_name}-cache")
    available = next(
        c for c in lws["status"]["conditions"] if c["type"] == "Available" and c["status"] == "True"
    )
    return round(utc(available["lastTransitionTime"]) - utc(lws["metadata"]["creationTimestamp"]), 2)


def wait_cache_sealed(job_name: str, timeout: int = 300) -> float:
    """Poll the head's /sealed once per second; return time.time() when it first answers 200.

    Inside the cluster the head is asked directly over HTTP at its pod IP: looking up the name
    of a pod that does not exist yet can be cached as "not found" and delay the first answer.
    From a laptop the request goes through the Kubernetes API server. The head answers 503
    until the cache is sealed.
    """
    head = f"{job_name}-cache-0"
    api_path = f"/api/v1/namespaces/{NAMESPACE}/pods/{head}:8080/proxy/sealed"
    pod_ip: list[str] = []

    def sealed() -> bool:
        if not IN_CLUSTER:
            return subprocess.run(["kubectl", "get", "--raw", api_path], capture_output=True).returncode == 0
        if not pod_ip:
            r = subprocess.run(
                ["kubectl", "get", "pod", head, "-n", NAMESPACE, "-o", "jsonpath={.status.podIP}"],
                capture_output=True, text=True,
            )
            if r.returncode != 0 or not r.stdout.strip():
                return False
            pod_ip.append(r.stdout.strip())
        try:
            return urllib.request.urlopen(f"http://{pod_ip[0]}:8080/sealed", timeout=3).status == 200
        except (urllib.error.URLError, OSError):  # 503, or not listening yet
            return False

    deadline = time.time() + timeout
    while time.time() < deadline:
        if sealed():
            return time.time()
        time.sleep(1)
    raise TimeoutError(f"{job_name}: cache not sealed after {timeout}s")


def wait_pods_gone(job_name: str, workers: int) -> None:
    """Wait until the cache's pods are really gone, so they do not hold the node's CPU."""
    gone = [f"pod/{job_name}-cache-0"] + [
        f"pod/{job_name}-cache-0-{n}" for n in range(1, workers + 1)
    ]
    subprocess.run(
        ["kubectl", "wait", "--for=delete", *gone, "-n", NAMESPACE, "--timeout=120s"], check=False
    )


def latest_metadata(spark, table: str) -> str:
    """Location of the newest metadata file of an Iceberg table (the cache's METADATA_LOC)."""
    return spark.sql(
        f"SELECT file FROM {table}.metadata_log_entries ORDER BY timestamp DESC LIMIT 1"
    ).collect()[0]["file"]


def run_standalone(args) -> None:
    """Benchmark the cache on its own, without a TrainJob.

    pull: Iceberg write, then a cache started on the table; load time = time until the
          cache is sealed minus the same for a cache loading an empty table.
    push: the empty cache is Available first; the clock covers the collect, then push and
          seal. The enriched data is persisted and counted before any timing.
    """
    tag = f"r{args.rows}_w{args.workers}_{args.spark}_{args.run}"
    job_name = "sa-" + tag.replace("_", "-")
    row = dict.fromkeys(FIELDS, "")
    row.update(
        timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        path=args.path,
        raw_rows=args.rows,
        cache_workers=args.workers,
        trainer_nodes=0,
        spark=args.spark,
        run=args.run,
        train_job=job_name,
    )
    notes = ["no-trainjob: standalone LeaderWorkerSet", "layer2: enrichment persisted before timing"]
    pf, deployed, empty_deployed = None, False, False
    empty_job = f"{job_name}-empty"
    spark_client = SparkClient(backend_config=KubernetesBackendConfig(namespace=NAMESPACE))
    before = {s.name for s in spark_client.list_sessions()}

    t0 = time.time()
    client, spark = spark_session(args.memory)
    row["session_s"] = round(time.time() - t0, 2)
    try:
        enriched = enrich(spark, args.rows)
        if args.spark == "warm":
            spark.read.json(raw_path(args.rows)).count()  # warm-up, not timed
        # Spark is lazy: persist + count make it do the enrichment now, so it is not
        # counted in the timed steps below.
        enriched = enriched.persist()
        row["enriched_rows"] = enriched.count()

        if args.path == "pull":
            table = f"lake.bench.reviews_{tag}"
            empty_table = f"lake.bench.reviews_empty_{tag}"
            spark.sql("CREATE NAMESPACE IF NOT EXISTS lake.bench")

            # Baseline: a cache loading an EMPTY table (a cache with no table never seals).
            # It is the fixed cost of starting a cache and loading something.
            enriched.limit(0).writeTo(empty_table).using("iceberg").createOrReplace()
            empty_loc = latest_metadata(spark, empty_table)
            t_empty = time.time()
            deploy_standalone_cache(
                empty_job, args.workers, "bench", f"reviews_empty_{tag}", empty_loc
            )
            empty_deployed = True
            row["empty_sealed_s"] = round(wait_cache_sealed(empty_job) - t_empty, 2)
            delete_standalone_cache(empty_job)
            empty_deployed = False
            # Wait until the baseline pods are really gone, so they do not hold the node's
            # CPU while the next cache starts. This is not timed.
            wait_pods_gone(empty_job, args.workers)  # not timed

            start = time.time()
            enriched.writeTo(table).using("iceberg").createOrReplace()
            row["write_s"] = round(time.time() - start, 2)
            metadata_loc = latest_metadata(spark, table)
            t_deploy = time.time()
            deploy_standalone_cache(
                job_name, args.workers, "bench", f"reviews_{tag}", metadata_loc
            )
            deployed = True
            end = wait_cache_sealed(job_name)
            row["sealed_s"] = round(end - t_deploy, 2)
            row["load_s"] = round(row["sealed_s"] - row["empty_sealed_s"], 2)
            notes.append("pull: cost = Iceberg write + load; load = sealed time minus empty-table baseline")
        else:
            # Push: the cache is started and Available before any timing, so only the
            # collect and the push + seal are measured.
            deploy_standalone_cache(job_name, args.workers, "bench", "reviews")
            deployed = True
            wait_cache_available(job_name, args.timeout)
            if IN_CLUSTER:
                wait_pod_ready(f"{job_name}-cache-0")
                endpoint = None
            else:
                pf, local_port = port_forward(job_name)
                endpoint = f"grpc://localhost:{local_port}"
            t_collect = time.time()
            arrow = enriched.toArrow().cast(SCHEMA)
            row["collect_s"] = round(time.time() - t_collect, 2)
            t_push = time.time()
            client.write_to_data_cache(arrow, job_name, endpoint=endpoint)
            row["write_s"] = round(time.time() - t_push, 2)
            end = time.time()
            start = t_collect
            notes.append("push: cache Available before timing; cost = collect + push and seal")
        wait_cache_available(job_name, args.timeout)
        row["cache_ready_s"] = standalone_cache_ready_s(job_name)
        row["time_to_data_s"] = round(end - start, 2)
        row["total_s"] = row["time_to_data_s"]
        if args.path == "pull":
            row["total_s"] = round(row["write_s"] + row["load_s"], 2)
        notes.append("no read-back")
    except Exception as e:  # record the failure instead of losing the run
        notes.append(f"FAILED: {type(e).__name__}: {e}")
        raise
    finally:
        row["notes"] = "; ".join(notes)
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        if RESULTS.exists():
            with RESULTS.open() as f:
                header = f.readline().strip().split(",")
            if header != FIELDS:
                RESULTS.rename(RESULTS.with_name(f"results.{int(time.time())}.csv"))
        new = not RESULTS.exists()
        with RESULTS.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(json.dumps(row, indent=2, default=str))
        if pf:
            pf.terminate()
        if deployed and not args.keep:
            delete_standalone_cache(job_name)
            wait_pods_gone(job_name, args.workers)  # so the next run does not compete for CPU
        if empty_deployed and not args.keep:
            delete_standalone_cache(empty_job)
            wait_pods_gone(empty_job, args.workers)
        if args.path == "pull" and not args.keep:
            spark.sql(f"DROP TABLE IF EXISTS lake.bench.reviews_{tag} PURGE")
            spark.sql(f"DROP TABLE IF EXISTS lake.bench.reviews_empty_{tag} PURGE")
        close_session(client, spark, before)


def layer1_meta(rows: int) -> dict:
    """What `prepare` saved for this size: row count and the two Iceberg tables."""
    path = LAYER1_DIR / f"meta_{rows}.json"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `benchmark.py prepare --rows {rows}` first")
    return json.loads(path.read_text())


def prepare(rows: int, memory: str) -> None:
    """Layer 1 setup, once per size: the fixed enriched data as Parquet, and the same data
    (plus an empty copy for the baseline) as Iceberg tables."""
    spark_client = SparkClient(backend_config=KubernetesBackendConfig(namespace=NAMESPACE))
    before = {s.name for s in spark_client.list_sessions()}
    client, spark = spark_session(memory)
    try:
        enriched = enrich(spark, rows).persist()
        meta = {"rows": enriched.count()}
        spark.sql("CREATE NAMESPACE IF NOT EXISTS lake.bench")
        for key, name, frame in (
            ("table", f"reviews_{rows}", enriched),
            ("empty", f"reviews_empty_{rows}", enriched.limit(0)),
        ):
            frame.writeTo(f"lake.bench.{name}").using("iceberg").createOrReplace()
            meta[key] = {"name": name, "metadata_loc": latest_metadata(spark, f"lake.bench.{name}")}
        LAYER1_DIR.mkdir(parents=True, exist_ok=True)
        pq.write_table(enriched.toArrow().cast(SCHEMA), LAYER1_DIR / f"enriched_{rows}.parquet")
        (LAYER1_DIR / f"meta_{rows}.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta, indent=2))
    finally:
        close_session(client, spark, before)


def wait_workers_resolve(job_name: str, workers: int, timeout: int = 120) -> None:
    """Wait until the worker pod names resolve in DNS: the head connects to them by name."""
    deadline = time.time() + timeout
    for n in range(1, workers + 1):
        name = f"{job_name}-cache-0-{n}.{job_name}-cache.{NAMESPACE}"
        while True:
            try:
                socket.getaddrinfo(name, CACHE_PORT)
                break
            except socket.gaierror:
                if time.time() > deadline:
                    raise TimeoutError(f"{name} does not resolve after {timeout}s")
                time.sleep(1)


def flight_client(job_name: str):
    """Arrow Flight client for the cache's head, through its Service (as the SDK does)."""
    return flight.connect(f"grpc://{job_name}-cache-service.{NAMESPACE}.svc:{CACHE_PORT}")


def cache_status(client) -> dict:
    """The head's status action: {"sealed": bool, "rows": int}."""
    options = flight.FlightCallOptions(timeout=10)
    (result,) = client.do_action(flight.Action("status", b""), options)
    return json.loads(result.body.to_pybytes())


def run_cache_only(args) -> None:
    """Layer 1: the cache alone, no Spark and no TrainJob. Run it from a pod in the cluster.

    push: the empty cache is Available and its worker names resolve; the clock covers
          do_put and seal.
    pull: a cache started on the Iceberg table; load time = time until /sealed answers 200
          minus the same for an empty table, both from the moment the cache is created.
    The data comes from `prepare`. The row count is checked with the head's status action.
    """
    if not IN_CLUSTER:
        raise SystemExit("run this from a pod in the cluster (no port-forward)")
    meta = layer1_meta(args.rows)
    tag = f"r{args.rows}_w{args.workers}_{args.run}"
    job_name = "co-" + tag.replace("_", "-")
    empty_job = f"{job_name}-empty"
    row = dict.fromkeys(FIELDS, "")
    row.update(
        timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        path=args.path,
        raw_rows=args.rows,
        enriched_rows=meta["rows"],
        cache_workers=args.workers,
        trainer_nodes=0,
        spark="none",
        run=args.run,
        train_job=job_name,
    )
    notes = ["no-spark: cache alone, run from a pod", "layer1: data saved by prepare"]
    deployed, empty_deployed = False, False
    try:
        if args.path == "pull":
            # Baseline: a cache loading an EMPTY table (a cache with no table never seals).
            t_empty = time.time()
            deploy_standalone_cache(
                empty_job, args.workers, "bench", meta["empty"]["name"], meta["empty"]["metadata_loc"]
            )
            empty_deployed = True
            row["empty_sealed_s"] = round(wait_cache_sealed(empty_job) - t_empty, 2)
            delete_standalone_cache(empty_job)
            empty_deployed = False
            wait_pods_gone(empty_job, args.workers)  # not timed
            t_deploy = time.time()
            deploy_standalone_cache(
                job_name, args.workers, "bench", meta["table"]["name"], meta["table"]["metadata_loc"]
            )
            deployed = True
            row["sealed_s"] = round(wait_cache_sealed(job_name) - t_deploy, 2)
            row["load_s"] = round(row["sealed_s"] - row["empty_sealed_s"], 2)
            row["time_to_data_s"] = row["sealed_s"]
            row["total_s"] = row["load_s"]
            notes.append("pull: load = sealed time minus empty-table baseline")
            wait_cache_available(job_name, args.timeout)
        else:
            table = pq.read_table(LAYER1_DIR / f"enriched_{args.rows}.parquet")  # not timed
            deploy_standalone_cache(job_name, args.workers, "bench", "reviews")
            deployed = True
            wait_cache_available(job_name, args.timeout)
            wait_pod_ready(f"{job_name}-cache-0")
            wait_workers_resolve(job_name, args.workers)
            client = flight_client(job_name)
            t_push = time.time()
            writer, _ = client.do_put(flight.FlightDescriptor.for_path("push"), table.schema)
            writer.write_table(table, max_chunksize=10_000)
            writer.close()
            list(client.do_action(flight.Action("seal", b"")))
            row["write_s"] = round(time.time() - t_push, 2)
            row["time_to_data_s"] = row["write_s"]
            row["total_s"] = row["write_s"]
            notes.append("push: cache Available and workers resolving before timing; do_put + seal")
        row["cache_ready_s"] = standalone_cache_ready_s(job_name)
        status = cache_status(flight_client(job_name))
        notes.append(f"status: sealed={status['sealed']}, rows={status['rows']}, expected {meta['rows']}")
        if not status["sealed"] or status["rows"] != meta["rows"]:
            raise RuntimeError(f"status check failed: {status}")
        notes.append("no read-back")
    except Exception as e:  # record the failure instead of losing the run
        notes.append(f"FAILED: {type(e).__name__}: {e}")
        raise
    finally:
        row["notes"] = "; ".join(notes)
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        if RESULTS.exists():
            with RESULTS.open() as f:
                header = f.readline().strip().split(",")
            if header != FIELDS:
                RESULTS.rename(RESULTS.with_name(f"results.{int(time.time())}.csv"))
        new = not RESULTS.exists()
        with RESULTS.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(json.dumps(row, indent=2, default=str))
        if deployed and not args.keep:
            delete_standalone_cache(job_name)
            wait_pods_gone(job_name, args.workers)  # so the next run does not compete for CPU
        if empty_deployed and not args.keep:
            delete_standalone_cache(empty_job)
            wait_pods_gone(empty_job, args.workers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--rows", type=int, required=True)
    gen.add_argument("--memory", default="2Gi")
    prep = sub.add_parser("prepare")
    prep.add_argument("--rows", type=int, required=True)
    prep.add_argument("--memory", default="2Gi")
    r = sub.add_parser("run")
    r.add_argument("--path", choices=["pull", "push"], required=True)
    r.add_argument("--rows", type=int, required=True)
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--nodes", type=int, default=2, help="trainer nodes")
    r.add_argument("--spark", choices=["cold", "warm"], default="warm")
    r.add_argument("--run", type=int, default=1)
    r.add_argument("--memory", default="2Gi", help="Spark driver and executor memory")
    r.add_argument("--timeout", type=int, default=3600)
    r.add_argument("--keep", action="store_true", help="keep the TrainJob and table")
    r.add_argument(
        "--no-trainjob",
        action="store_true",
        help="deploy the cache on its own as a LeaderWorkerSet and skip the trainers",
    )
    r.add_argument(
        "--no-spark",
        action="store_true",
        help="layer 1: the cache alone, from a pod, using the data saved by prepare",
    )
    args = parser.parse_args()
    if args.cmd == "generate":
        generate(args.rows, args.memory)
    elif args.cmd == "prepare":
        prepare(args.rows, args.memory)
    elif args.no_spark:
        run_cache_only(args)
    elif args.no_trainjob:
        run_standalone(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
