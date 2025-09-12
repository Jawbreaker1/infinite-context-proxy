from proxy.services.upstream_client import UpstreamClient


def test_upstream_build_url_variants():
    u1 = UpstreamClient("http://host:1234")
    assert u1.build_url("/chat/completions").endswith("/v1/chat/completions")
    assert u1.build_url("v1/chat/completions").endswith("/v1/v1/chat/completions") is False

    u2 = UpstreamClient("http://host:1234/v1")
    assert u2.build_url("/chat/completions").endswith("/v1/chat/completions")
    assert u2.build_url("/v1/chat/completions").endswith("/v1/v1/chat/completions") is False

