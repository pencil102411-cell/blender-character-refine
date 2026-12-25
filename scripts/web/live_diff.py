"""上公网前后用：逐个文件比对本地打包结果和线上，列出要传的和传漏的。只发 HEAD，不下载内容。
python live_diff.py 本地dist目录 https://网址/ [--skip media/ ...] [--show 200]

一定在打包之后再跑：带哈希名的文件每次打包都会变，拿打包前的清单会漏传（参考项目漏过一个后台线程文件，线上直接加载失败）。
对象存储的 ETag 一般就是 MD5，能逐字节确认；拿不到 MD5 的只比大小，标成“只比了大小”，这些要另外抽查。
每个文件查两遍：绕开缓存看传上去没有，再按访客的方式看拿到的是哪份。“缓存没刷新”就是传好了、但加速节点还在发旧的。
退出码 0 是全部一致，1 是有不同、缺少或缓存没刷新。
"""
import argparse, hashlib, re, time, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

a = argparse.ArgumentParser()
a.add_argument("dist"); a.add_argument("url")
a.add_argument("--skip", nargs="*", default=[], help="不比的目录前缀"); a.add_argument("--show", type=int, default=200)
o = a.parse_args()
root = Path(o.dist)
files = sorted(p for p in root.rglob("*") if p.is_file() and not any(p.relative_to(root).as_posix().startswith(s) for s in o.skip))
if not files:
    raise SystemExit(f"{root} 里没有文件")


def ask(url, data, name):
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "live-diff", "Accept-Encoding": "identity"})
    for again in range(3):
        try:
            with urllib.request.urlopen(request, timeout=20) as r:
                tag = (r.headers.get("ETag") or "").removeprefix("W/").strip('"').lower()
                size = r.headers.get("Content-Length")
                if "text/html" in (r.headers.get("Content-Type") or "") and not name.endswith(".html"):
                    return "缺少（服务器拿网页顶替）"
            break
        except urllib.error.HTTPError as e:
            return "缺少" if e.code == 404 else f"HTTP {e.code}"
        except OSError as e:
            if again == 2:
                return f"连不上：{e}"
            time.sleep(1)
    if re.fullmatch(r"[0-9a-f]{32}", tag):
        return "一致" if tag == hashlib.md5(data).hexdigest() else "不同"
    if size is None:
        return "没给大小，没法比"
    return "只比了大小" if int(size) == len(data) else "不同"


def look(path):
    name = path.relative_to(root).as_posix()
    data = path.read_bytes()
    url = urllib.parse.urljoin(o.url.rstrip("/") + "/", urllib.parse.quote(name))
    state = ask(url + f"?check={time.time_ns()}", data, name)      # 带随机参数，绕开加速节点的缓存，看文件传上去没有
    if state in ("一致", "只比了大小"):
        seen = ask(url, data, name)                                 # 不带参数，看访客真正拿到的是哪份
        if seen not in ("一致", "只比了大小"):
            state = "缓存没刷新"
    return name, len(data), state


with ThreadPoolExecutor(8) as pool:
    found = list(pool.map(look, files))
wrong = [f for f in found if f[2] not in ("一致", "只比了大小")]
loose = sum(f[2] == "只比了大小" for f in found)
# 上传顺序：先代码和资源，再首页。首页先上去的话，这段时间进来的人会要到还没传的文件
wrong.sort(key=lambda f: (f[0].endswith(".html"), f[0]))
for name, size, state in wrong[:o.show]:
    print(f"{state}  {size / 1024:9.0f} KB  {name}")
print(f"共 {len(found)} 个：一致 {len(found) - len(wrong) - loose}，只比了大小 {loose}，要处理 {len(wrong)}（{sum(f[1] for f in wrong) / 1048576:.1f} MB）")
raise SystemExit(1 if wrong else 0)
