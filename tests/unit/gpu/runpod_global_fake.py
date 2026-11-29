"""A fake REST v2 of RunPod for the presets on a global volume (MFL056, §8 of the plan): global volumes, endpoints with
their workers and data centers, the catalogue of the GPUs by cloud with the availability, the catalogue of the data
centers, the billing routes. Synthetic values only: the readings of the catalogue have the form of the reading of
25/11 (`sources/runpod/2026-11-25-catalog-gpus-serverless-secure.json` of the GPU corpus), never its account data.
Used through `httpx.MockTransport`: no network."""
import copy
import json

import httpx

from markdown_for_llms.engine import envfile
from markdown_for_llms.gpu import presets
from markdown_for_llms.gpu import providers as pv

KEY = "synthetic-key-0000"


def preset(name="runpod-serverless-global"):
    """A preset of the versioned file, read when a test runs (on the base of the run it is absent: the test fails
    there on its assertion, never at its collection)."""
    return presets.load()[name]


def gpu(gid, dcs, secure=True, community=True, availability="LOW"):
    entry = {"id": gid, "pool": pv.POOL, "memory": 24, "secure": secure, "community": community,
             "price": {"community": 0.16, "secure": 0.27, "serverless": 0.75},
             "availability": "MEDIUM" if dcs else "NONE"}
    if dcs:
        entry["dataCenters"] = [{"id": d, "name": d, "availability": availability} for d in dcs]
    return entry


def secure_reading():
    """The pool AMPERE_24 with cloud=SECURE, in the form of 25/11: the A5000 in four data centers, the MIG in three."""
    return [gpu("NVIDIA GeForce RTX 3090", []), gpu("NVIDIA L4", [], community=False),
            gpu("NVIDIA RTX A5000", ["CA-MTL-1", "EU-SE-1", "US-CA-2", "US-IL-1"]),
            gpu("NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb", ["EUR-IS-2", "US-NE-1", "US-WA-1"],
                community=False),
            {"id": "NVIDIA H100", "pool": "HOPPER_80", "secure": True, "price": {"serverless": 2.5}}]


def community_reading(dcs=("EU-RO-1",)):
    """The pool with cloud=COMMUNITY: by default a data center outside both lists."""
    return [gpu("NVIDIA GeForce RTX 3090", list(dcs)), gpu("NVIDIA L4", [], community=False),
            gpu("NVIDIA RTX A5000", list(dcs)),
            gpu("NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb", [], community=False)]


def endpoint(p=None, name="mdf-surya-global-0a1b2c", eid="ep1", volume_id="gv1"):
    body = pv.create_body(name, volume_id, None, preset=p or preset())
    return dict(copy.deepcopy(body), id=eid, version=1, networkVolumes=[], mounts=dict(body["mounts"], network=[]),
                gpu=dict(body["gpu"], count=1))


class FakeGlobal:
    """One account with the global volume of the preset and one endpoint of it, at rest. `secure`, `community`,
    `volumes`, `endpoints` and `workers` (by endpoint id) can be changed by a test; `calls` records (method, path,
    params, body). `fail` maps (method, path) to a status; `read_back` changes what a GET of an endpoint returns."""

    def __init__(self, p=None, with_endpoint=True):
        self.preset = p = p or preset()
        self.secure, self.community = secure_reading(), community_reading()
        self.volumes = [{"id": "gv1", "name": p["volume"]["name"], "createdAt": "2026-11-28T10:00:00Z",
                         "createdByUserId": None}]
        self.endpoints = {"ep1": endpoint(p)} if with_endpoint else {}
        self.workers = {"ep1": []}
        self.dcs = [{"id": d, "name": d, "networkVolumeTypes": ["STANDARD"]}
                    for d in ("CA-MTL-1", "EU-SE-1", "US-CA-2", "US-IL-1", "EUR-IS-2", "US-NE-1", "US-WA-1")]
        self.calls, self.fail, self.read_back = [], {}, None
        self.billing = {}
        self.next_id = 2

    @property
    def ep(self):
        return self.endpoints["ep1"]

    def facts(self):
        return copy.deepcopy((self.volumes, self.secure, self.dcs, self.community))

    def __call__(self, request):
        path, method = request.url.path.split("/v2", 1)[1], request.method
        params = dict(request.url.params)
        body = json.loads(request.content) if request.content else None
        self.calls.append((method, path, params, body))
        if (method, path) in self.fail:
            return httpx.Response(self.fail[(method, path)], json={"error": "synthetic"})
        if path == "/global-volumes" and method == "GET":
            return httpx.Response(200, json={"globalVolumes": self.volumes,
                                             "pagination": {"nextCursor": None, "hasNextPage": False}})
        if path == "/global-volumes" and method == "POST":
            vol = {"id": "gv%d" % self.next_id, "name": body["name"], "createdAt": "2026-11-28T11:00:00Z",
                   "createdByUserId": None}
            self.next_id += 1
            self.volumes.append(vol)
            return httpx.Response(201, json=vol)
        if path.startswith("/global-volumes/") and method == "DELETE":
            vid = path.rsplit("/", 1)[1]
            if any(vid in [m.get("volumeId") for m in (e.get("mounts") or {}).get("global") or []]
                   for e in self.endpoints.values()):
                return httpx.Response(409, json={})
            self.volumes = [v for v in self.volumes if v["id"] != vid]
            return httpx.Response(204)
        if path == "/network-volumes":
            return httpx.Response(200, json={"networkVolumes": []})
        if path == "/serverless" and method == "GET":
            return httpx.Response(200, json={"endpoints": [{"id": e["id"], "name": e["name"]}
                                                           for e in self.endpoints.values()], "pagination": {}})
        if path == "/serverless" and method == "POST":
            eid = "ep%d" % self.next_id
            self.next_id += 1
            ep = dict(copy.deepcopy(body), id=eid, version=1, networkVolumes=[],
                      mounts=dict(body.get("mounts") or {}, network=[]), gpu=dict(body.get("gpu") or {}, count=1))
            self.endpoints[eid] = ep
            self.workers[eid] = []
            return httpx.Response(201, json=ep)
        if path.startswith("/serverless/") and path.count("/") == 2:
            eid = path.rsplit("/", 1)[1]
            if eid not in self.endpoints:
                return httpx.Response(404, json={})
            ep = self.endpoints[eid]
            if method == "GET":
                out = copy.deepcopy(ep)
                if self.read_back is not None:
                    self.read_back(out)
                return httpx.Response(200, json=out)
            if method == "PATCH":
                if "workers" in body:
                    body["workers"] = dict(ep["workers"], **body["workers"])
                if "gpu" in body:
                    body["gpu"] = dict(ep["gpu"], **body["gpu"])
                ep.update(body)
                ep["version"] = ep.get("version", 1) + 1
                return httpx.Response(200, json=ep)
            if method == "DELETE":
                del self.endpoints[eid]
                return httpx.Response(204)
        if path.startswith("/serverless/") and path.endswith("/workers"):
            eid = path.split("/")[2]
            ws = self.workers.get(eid) or []
            summary = {k: sum(1 for w in ws if w.get("status") == k.upper())
                       for k in ("running", "idle", "initializing", "throttled", "unhealthy")}
            summary["total"] = len(ws)
            return httpx.Response(200, json={"workers": ws, "summary": summary, "endpointVersion": 1})
        if path == "/catalog/gpus":
            if params.get("cloud") == "COMMUNITY":
                return httpx.Response(200, json={"gpus": self.community})
            return httpx.Response(200, json={"gpus": self.secure})
        if path == "/catalog/datacenters":
            return httpx.Response(200, json={"dataCenters": self.dcs})
        if path.startswith("/billing"):
            return httpx.Response(200, json=self.billing.get(path, {"records": [], "metadata": {}}))
        return httpx.Response(404, json={})


def runpod(fake, name="mdf-surya-global-0a1b2c", p=None, **kw):
    return pv.RunPod(envfile.Secret(KEY), name, transport=httpx.MockTransport(fake), preset=p or fake.preset, **kw)
