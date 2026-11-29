"""Statements of the guide and of `.env.example` that the tranche B of MFL023 made false or left out (MFL023 B10, C-DB-NB1
of the review of the diff B): the route marker-server runs in the archive on the GPU presets of the instance; the floor
of readiness of `mdf convert` is the same on RunPod and on Modal (`engine.servers.DEFAULTS`); `runpod_endpoint.py
delete` removes the endpoint and, by the public REST v2, its template; the worker reads the keys of the GPU sessions by name from
the env file of the user, a private file (since MFL051 the one `.env`, mounted in the containers)."""
from pathlib import Path

from markdown_for_llms.engine import servers

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs" / "how-to" / "convert-documents.md"
ENV_EXAMPLE = ROOT / ".env.example"


def one_line(path):
    return " ".join(path.read_text().split())


def test_the_route_in_the_archive():
    text = one_line(GUIDE)
    assert "the archive of the product refuses it (`route_not_in_product`" not in text
    assert "the archive of the product refuses it with `route_not_in_product` in this version" not in text
    assert "only without a `gpu_preset`" in text


def test_the_floor_of_readiness_on_both_providers():
    floor = servers.DEFAULTS["runpod"]["ready_within"]
    assert servers.DEFAULTS["modal"]["ready_within"] == floor
    text = one_line(GUIDE)
    assert "1200 s on Modal" not in text
    assert "%d s on RunPod and on Modal by default" % floor in text


def test_the_delete_of_an_endpoint_and_its_template():
    text = one_line(GUIDE)
    assert "`templateId`" in text
    assert "`template: forbidden`" in text


def test_the_keys_of_the_gpu_sessions_in_env_example():
    text = one_line(ENV_EXAMPLE)
    # MFL051: one env file, mounted in the containers; the statement keeps its three parts (by name, from the file
    # and never an environment, a private file that is not a link)
    assert "The worker and the `mdf` tool read a key by name from this file each time they use it" in text
    assert "no key is ever in the environment of a container" in text
    assert "`make up` gives this file mode 0600; a link, or a file of another user, is refused" in text


CONTAINERS = ROOT / "docs" / "how-to" / "run-in-containers.md"


def test_the_presets_on_a_global_volume_in_the_guides_and_env_example():
    """MFL056 (App. E.1, E.3): the experimental and designed statuses, the commands of make, the verification before a
    conversion, the delete of a global volume never automatic, and the 15 days of RunPod; the old statements gone."""
    env = one_line(ENV_EXAMPLE)
    assert "or experimental, never a superseded or a designed one" in env
    assert "experimental runpod-serverless-global (RunPod on a global volume" in env
    assert "only supported presets on a network volume" not in env
    guide = one_line(GUIDE)
    for line in ('`make runpod ARGS="…"` for `runpod_endpoint.py` and `make runpod-session ARGS="…"` for `session.py`',
                 "a designed preset was never run and cannot be enabled (`gpu_preset_unverified`)",
                 "it never lists the templates and never touches a volume",
                 "a global volume until `delete-volume --preset NAME --confirm VOLUME`",
                 "A preset on a global volume also needs a valid verification of its volume (`gpu_volume_unverified`",
                 "and so does `session.py run --preset NAME`"):
        assert line in guide, line
    assert "a preset on a global volume is refused (`gpu_volume_unsupported`)" not in guide
    containers = one_line(CONTAINERS)
    assert "## The RunPod presets on a global volume (experimental)" in CONTAINERS.read_text()
    for line in ("The caps first.", "--allow-download --levers compile-cache-populate -- populate",
                 "-- verify-volume", "RunPod deletes a global volume 15 days after the balance of the account reaches "
                 "zero.", "`worker_outside_data_centers`", 'make runpod-session ARGS="disarm --name N"'):
        assert line in containers, line
