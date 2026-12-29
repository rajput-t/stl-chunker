"""Turn whatever the user gives (a path, a link, a zip, a web page with models on it) into one model file."""
import html
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

MODELS = (".stl", ".3mf", ".obj", ".step", ".stp", ".ply", ".off", ".glb", ".gltf")
LIMIT = 4 * 2**30          # bytes; far above any real model, but stops an endless download
INSIDE = "::"              # "set.zip::helmet.stl" names one file inside a zip


class SourceError(RuntimeError):
    pass


class Choose(SourceError):
    """Several models were found. `options` is a list of (label, what to ask for next)."""
    def __init__(self, options):
        self.options = options
        super().__init__("several models were found; give one of these instead:\n"
                         + "\n".join(f"  {ref}" for _, ref in options))


def fetch(text, folder, log=lambda *_: None, stop=lambda: False):
    """Return the path of a model file on this computer. Links are downloaded into `folder`."""
    text = str(text).strip().strip('"').strip("'").strip()
    if not text:
        raise SourceError("give a file, a path or a link")
    if text.lower().startswith("file:"):
        text = urllib.request.url2pathname(urllib.parse.urlsplit(text).path)
    if re.match(r"https?://", text, re.I):
        path = download(text, folder, log, stop)
    elif re.match(r"www\.|[\w-]+(\.[\w-]+)+/", text) and not Path(text).exists():
        path = download("https://" + text, folder, log, stop)
    else:
        zipped, inside, member = text.partition(INSIDE)
        path = Path(zipped).expanduser()
        if inside:
            return unzip(path, folder, member)
        if path.is_dir():
            found = sorted(p for p in path.iterdir() if p.suffix.lower() in MODELS + (".zip",))
            if not found:
                raise SourceError(f"there is no 3D model in the folder {path}")
            if len(found) > 1:
                raise Choose([(p.name, str(p)) for p in found[:200]])
            path = found[0]
        if not path.is_file():
            raise SourceError(f"there is no file at {path}")
    if path.suffix.lower() == ".zip":
        return unzip(path, folder)
    if path.suffix.lower() not in MODELS:
        kind = sniff(path)
        if kind == ".zip":
            return unzip(path, folder)
        raise SourceError(f"{path.name} is not a 3D model this can read. It reads "
                          + ", ".join(m[1:].upper() for m in MODELS) + " and ZIP.")
    return path


def sniff(path):
    """What the file really is, judged by its content. None if unknown."""
    with open(path, "rb") as f:
        head = f.read(1024)
    text = head.lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    if text.startswith((b"<!doctype html", b"<html", b"<head", b"<!--")):
        return ".html"
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(path) as z:
                return ".3mf" if any(n.lower().endswith("3dmodel.model") for n in z.namelist()) else ".zip"
        except zipfile.BadZipFile:
            return None
    if len(head) >= 84 and Path(path).stat().st_size == 84 + 50 * int.from_bytes(head[80:84], "little"):
        return ".stl"
    for start, kind in ((b"solid", ".stl"), (b"gltf", ".glb"), (b"ply", ".ply"), (b"off", ".off"),
                        (b"iso-10303-21", ".step")):
        if text.startswith(start):
            return kind
    return None


def direct(url):
    """Links that open a viewer page, rewritten to the file itself."""
    u = urllib.parse.urlsplit(url)
    host, query = u.netloc.lower().removeprefix("www."), urllib.parse.parse_qs(u.query)
    if host == "github.com" and "/blob/" in u.path:
        return urllib.parse.urlunsplit(u._replace(path=u.path.replace("/blob/", "/raw/", 1)))
    if host in ("drive.google.com", "docs.google.com"):
        m = re.search(r"/d/([\w-]+)", u.path)
        ident = m[1] if m and "/folders/" not in u.path else query.get("id", [None])[0]
        if ident:
            return f"https://drive.usercontent.google.com/download?id={ident}&export=download&confirm=t"
    if host == "dropbox.com":
        query["dl"] = ["1"]
        return urllib.parse.urlunsplit(u._replace(query=urllib.parse.urlencode(query, doseq=True)))
    return url


def _ascii(url):
    """Links pasted from a browser may hold spaces or accents, which a request cannot."""
    u = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((u.scheme, u.netloc.encode("idna").decode(), urllib.parse.quote(u.path, "/%:@!$&'()*+,;=~"),
                                    urllib.parse.quote(u.query, "/%:@!$&'()*+,;=~?"), ""))


def download(url, folder, log, stop, follow=True):
    host = urllib.parse.urlsplit(url).netloc
    by_hand = "Download it in your browser, then drop the file here."
    log(f"Downloading from {host}")
    request = urllib.request.Request(_ascii(direct(url)), headers={"User-Agent": "stl-chunker", "Accept": "*/*"})
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    part = unused(folder / "download.part")
    try:
        with urllib.request.urlopen(request, timeout=30) as r:
            total, done, shown = int(r.headers.get("Content-Length") or 0), 0, -1
            if total > min(LIMIT, shutil.disk_usage(folder).free - 2**30):
                raise SourceError(f"the file is {total / 1e9:.1f} GB, too large for the free disk space or the 4 GB limit")
            name = r.headers.get_filename() or urllib.parse.unquote(urllib.parse.urlsplit(r.url).path).split("/")[-1]
            final = r.url
            with open(part, "wb") as f:
                while block := r.read(1 << 18):
                    if stop():
                        raise SourceError("the download was cancelled")
                    f.write(block)
                    done += len(block)
                    if done > LIMIT:
                        raise SourceError("the file is over the 4 GB limit")
                    if done // 2**20 > shown:
                        shown = done // 2**20
                        log(f"Downloaded {done / 1e6:.0f} MB" + (f" of {total / 1e6:.0f} MB" if total else ""))
            if total and done < total:
                raise SourceError("the connection broke off before the whole file arrived. Try again.")
        kind = sniff(part)
        named = Path(name).suffix.lower()
        if kind == ".html":
            if follow:
                options = links(part.read_text("utf-8", "replace"), final)
                if len(options) == 1:
                    return download(options[0][1], folder, log, stop, follow=False)
                if options:
                    raise Choose(options)
            raise SourceError(f"{host} answered with a web page that has no direct link to a model. {by_hand}")
        kind = kind or (named if named in MODELS else None)
        if not kind:
            raise SourceError(f"what {host} sent is not a 3D model this can read ({name or 'no name'})")
        target = unused(folder / (clean(Path(name).stem) + (named if named in (".stp", ".gltf") else kind)))
        part.replace(target)
        return target
    except urllib.error.HTTPError as err:
        why = {401: "wants you to sign in", 403: "does not allow direct downloads", 404: "has no file at that link"}
        raise SourceError(f"{host} {why.get(err.code, f'answered with error {err.code}')}."
                          + ("" if err.code == 404 else " " + by_hand)) from err
    except (urllib.error.URLError, TimeoutError, ConnectionError, UnicodeError) as err:
        raise SourceError(f"{host or url} could not be reached ({getattr(err, 'reason', err)})") from err
    finally:
        part.unlink(missing_ok=True)


def links(page, base):
    """Every model file a web page points to, in its links or its embedded data."""
    page = html.unescape(page).replace("\\/", "/").replace("\\u002F", "/")
    ends = "|".join(m[1:] for m in MODELS if m != ".gltf") + "|zip"
    found = {}
    for quoted in re.findall(rf"""["'(]([^"'()<>\s]+?\.(?:{ends})(?:\?[^"'()<>\s]*)?)["')]""", page, re.I):
        url = urllib.parse.urljoin(base, quoted)
        if url.lower().startswith(("http://", "https://")):
            found.setdefault(url, urllib.parse.unquote(urllib.parse.urlsplit(url).path).split("/")[-1])
    models = [(n, u) for u, n in found.items() if not n.lower().endswith(".zip")]
    return (models or [(n, u) for u, n in found.items()])[:200]


def unzip(path, folder, member=None):
    try:
        with zipfile.ZipFile(path) as z:
            names = [i for i in z.infolist() if Path(i.filename).suffix.lower() in MODELS
                     and not i.is_dir() and not i.filename.startswith("__MACOSX")]
            if member:
                names = [i for i in names if i.filename == member]
            if not names:
                raise SourceError(f"there is no 3D model {'called ' + member + ' ' if member else ''}in {path.name}")
            if len(names) > 1:
                raise Choose([(i.filename, f"{path}{INSIDE}{i.filename}") for i in names[:200]])
            info = names[0]
            Path(folder).mkdir(parents=True, exist_ok=True)
            if info.file_size > min(LIMIT, shutil.disk_usage(folder).free - 2**30):
                raise SourceError(f"{info.filename} is too large to unpack")
            inner = Path(info.filename)
            target = unused(Path(folder) / (clean(inner.stem) + inner.suffix.lower()))
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            return target
    except (zipfile.BadZipFile, FileNotFoundError, NotImplementedError) as err:
        raise SourceError(f"{path.name} could not be opened as a zip file") from err
    except RuntimeError as err:
        if "password" in str(err):
            raise SourceError(f"{path.name} is protected by a password") from err
        raise


def clean(name):
    """A safe Windows file name."""
    name = re.sub(r"[^\w .()-]+", "_", name).strip(" .")[:80] or "model"
    return name + "_" if re.fullmatch(r"(?i)con|prn|aux|nul|(com|lpt)\d", name) else name


def unused(path):
    """The path itself, or the same name with a number when it is taken."""
    path, n = Path(path), 2
    first = path
    while path.exists():
        path = first.with_name(f"{first.stem}-{n}{first.suffix}")
        n += 1
    return path
