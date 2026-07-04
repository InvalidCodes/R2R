from r2r.sanitize import sanitize_html

RAW = """<html><head>
<base href="https://cdn.example.com/">
<script src="https://cdn.evil.com/track.js"></script>
<script>
  var x = 1; document.write(x);
</script>
<style>
  .bg { background: url(https://cdn.example.com/bg.png); }
  @import "https://cdn.example.com/extra.css";
</style>
</head>
<body>
  <div onclick="alert(1)" class="card">卡片</div>
  <img src="//cdn.example.com/icon.png">
  <a href="https://shop.example.com/item">商品</a>
  <p>请访问 https://example.com 获取帮助</p>
</body></html>"""


def test_scripts_removed():
    out, rep = sanitize_html(RAW)
    assert "<script" not in out.lower()
    assert rep.scripts_removed >= 2


def test_event_handlers_removed():
    out, _ = sanitize_html(RAW)
    assert "onclick" not in out.lower()


def test_external_urls_neutralized_in_attrs_and_css():
    out, rep = sanitize_html(RAW)
    assert 'src="about:blank"' in out
    assert 'href="about:blank"' in out
    assert "url(about:blank)" in out
    assert "@import" not in out
    assert "<base" not in out.lower()
    assert rep.urls_neutralized >= 3


def test_visible_text_urls_untouched():
    out, _ = sanitize_html(RAW)
    assert "请访问 https://example.com 获取帮助" in out


def test_determinism_style_injected_once():
    out1, _ = sanitize_html(RAW)
    out2, _ = sanitize_html(out1)
    assert out1.count('data-r2r="determinism"') == 1
    assert out2.count('data-r2r="determinism"') == 1


def test_no_head_still_works():
    out, rep = sanitize_html("<div>plain</div>")
    assert 'data-r2r="determinism"' in out
    assert rep.notes
