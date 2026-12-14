"""
In-app auto-updater for Metallography Stitcher using GitHub Releases.
Supports setup (Inno Setup), singlefile (.exe), portable (.zip), and source modes
with SHA-256 verification, daemon thread workers, and safe Windows self-replacement.
"""
import os
import sys
import re
import time
import json
import glob
import hashlib
import zipfile
import shutil
import tempfile
import threading
import subprocess
import urllib.parse
import urllib.request
import urllib.error

from PyQt5.QtCore import Qt, QObject, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QPlainTextEdit, QProgressBar, QMessageBox
)

import theme
from i18n import tr

APP_NAME = "金相显微拼图工作台"
APP_VERSION = "2.0.0"
GITHUB_REPO = "xiangzhuo-abc/metallographic-stitcher"
RELEASES_API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
RELEASES_PAGE_URL = f"https://github.com/{GITHUB_REPO}/releases/latest"

_APPDATA_ROOT = os.environ.get("APPDATA") or os.path.expanduser("~")
UPDATE_PREFS_FILE = os.path.join(_APPDATA_ROOT, APP_NAME, "update_prefs.json")


def parse_version(ver_str):
    """Parse core version string (before '-' / '+') into an integer tuple."""
    if not ver_str:
        return ()
    s = str(ver_str).strip().lstrip("vV")
    core = s.split("+", 1)[0].split("-", 1)[0]
    nums = re.findall(r"\d+", core)
    return tuple(int(x) for x in nums) if nums else ()


def _parse_semver(ver_str):
    """Return (core_tuple, is_stable_int, pre_parts) for semver prerelease-aware comparison."""
    if not ver_str:
        return (), 1, ()
    s = str(ver_str).strip().lstrip("vV").split("+", 1)[0]
    if "-" in s:
        core_str, pre_str = s.split("-", 1)
        is_stable = 0
        pre_parts = []
        for tok in pre_str.split("."):
            if tok.isdigit():
                pre_parts.append((0, int(tok)))
            elif tok:
                pre_parts.append((1, tok.lower()))
        pre_tuple = tuple(pre_parts)
    else:
        core_str = s
        is_stable = 1
        pre_tuple = ()
    nums = re.findall(r"\d+", core_str)
    core_tuple = tuple(int(x) for x in nums) if nums else ()
    return core_tuple, is_stable, pre_tuple


def is_newer_version(remote_ver, local_ver=APP_VERSION):
    """Return True if remote_ver is strictly newer than local_ver (prereleases < stable)."""
    rc, rs, rp = _parse_semver(remote_ver)
    lc, ls, lp = _parse_semver(local_ver)
    if not rc or not lc:
        return False
    n = max(len(rc), len(lc))
    rc_pad = rc + (0,) * (n - len(rc))
    lc_pad = lc + (0,) * (n - len(lc))
    return (rc_pad, rs, rp) > (lc_pad, ls, lp)


def _is_safe_url(url):
    """Allow only https:// URLs, plus http://127.0.0.1|localhost for local testing."""
    try:
        parsed = urllib.parse.urlparse(str(url or "").strip())
    except Exception:
        return False
    scheme = parsed.scheme.lower()
    if scheme == "https" and bool(parsed.netloc):
        return True
    if scheme == "http" and (parsed.hostname or "").lower() in ("127.0.0.1", "localhost"):
        return True
    return False


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _is_safe_url(newurl):
            raise urllib.error.URLError(tr("err.bad_redirect"))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_SAFE_OPENER = urllib.request.build_opener(_SafeRedirectHandler)


def detect_install_mode():
    """Detect current execution mode: 'source' | 'setup' | 'portable' | 'singlefile'."""
    if not getattr(sys, "frozen", False):
        return "source"
    exe_dir = os.path.dirname(os.path.abspath(sys.executable))
    if os.path.isdir(os.path.join(exe_dir, "_internal")):
        if glob.glob(os.path.join(exe_dir, "unins*.exe")):
            return "setup"
        return "portable"
    return "singlefile"


def is_dir_writable(dir_path):
    """Test whether dir_path allows creating and deleting a file."""
    if not dir_path or not os.path.isdir(dir_path):
        return False
    probe = os.path.join(dir_path, f".write_probe_{os.getpid()}.tmp")
    try:
        with open(probe, "wb") as f:
            f.write(b"1")
        os.remove(probe)
        return True
    except Exception:
        try:
            if os.path.exists(probe):
                os.remove(probe)
        except Exception:
            pass
        return False


def load_ignored_version(prefs_path=UPDATE_PREFS_FILE):
    """Return ignored release tag string or empty string."""
    if not prefs_path or not os.path.isfile(prefs_path):
        return ""
    try:
        with open(prefs_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return str(data.get("ignored_tag", "") or "")
    except Exception:
        pass
    return ""


def save_ignored_version(tag, prefs_path=UPDATE_PREFS_FILE):
    """Persist ignored release tag string to JSON prefs file."""
    try:
        os.makedirs(os.path.dirname(prefs_path), exist_ok=True)
        with open(prefs_path, "w", encoding="utf-8") as f:
            json.dump({"ignored_tag": str(tag or "")}, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def _extract_sha256(asset):
    digest = str(asset.get("digest", "") or "").strip()
    if digest.lower().startswith("sha256:"):
        return digest.split(":", 1)[1].strip().lower()
    return ""


def _normalize_asset(asset):
    return {
        "name": str(asset.get("name", "") or ""),
        "label": str(asset.get("label", "") or ""),
        "url": str(asset.get("browser_download_url", "") or ""),
        "size": int(asset.get("size", 0) or 0),
        "sha256": _extract_sha256(asset),
    }


def select_best_asset(assets, install_mode):
    """Select the best matching GitHub Release asset for install_mode (strictly typed)."""
    if install_mode == "source" or not assets:
        return None

    exes = []
    zips = []
    for raw in assets:
        if not isinstance(raw, dict):
            continue
        url = str(raw.get("browser_download_url", "") or "")
        if not url:
            continue
        name_l = str(raw.get("name", "") or "").lower()
        label_l = str(raw.get("label", "") or "").lower()
        tag_txt = f"{name_l} {label_l}"
        if name_l.endswith(".exe") or label_l.endswith(".exe"):
            exes.append((tag_txt, raw))
        elif name_l.endswith(".zip") or label_l.endswith(".zip"):
            zips.append((tag_txt, raw))

    def _is_setup(txt):
        return ("setup" in txt) or ("installer" in txt) or ("安装版" in txt)

    def _is_singlefile(txt):
        return (("singlefile" in txt) or ("单文件" in txt)) and not _is_setup(txt)

    def _is_portable(txt):
        return ("portable" in txt) or ("绿色" in txt)

    if install_mode == "setup":
        for txt, a in exes:
            if _is_setup(txt):
                return _normalize_asset(a)
        return None

    if install_mode == "singlefile":
        for txt, a in exes:
            if _is_singlefile(txt):
                return _normalize_asset(a)
        for txt, a in exes:
            if not _is_setup(txt):
                return _normalize_asset(a)
        return None

    if install_mode == "portable":
        for txt, a in zips:
            if _is_portable(txt):
                return _normalize_asset(a)
        if zips:
            return _normalize_asset(zips[0][1])
        return None

    return None


class _DaemonWorkerBase(QObject):
    """Daemon-thread QObject bridge that never aborts Qt if the window closes mid-request."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._thread = None
        self._cancelled = False

    def isRunning(self):
        return bool(self._thread is not None and self._thread.is_alive())

    def cancel(self):
        self._cancelled = True

    def wait(self, timeout_ms=None):
        t = self._thread
        if t is None or not t.is_alive():
            return True
        timeout_s = None if timeout_ms is None else max(0.0, float(timeout_ms) / 1000.0)
        t.join(timeout=timeout_s)
        return not t.is_alive()

    def start(self):
        if self.isRunning():
            return
        self._cancelled = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _safe_emit(self, sig, *args):
        if self._cancelled:
            return
        try:
            sig.emit(*args)
        except RuntimeError:
            pass

    def _run(self):
        raise NotImplementedError


class UpdateCheckWorker(_DaemonWorkerBase):
    update_available = pyqtSignal(dict)
    up_to_date = pyqtSignal(str)
    check_failed = pyqtSignal(str)

    def __init__(self, current_version=APP_VERSION, api_url=RELEASES_API_URL, timeout=10, parent=None):
        super().__init__(parent)
        self.current_version = str(current_version)
        self.api_url = str(api_url)
        self.timeout = int(timeout)

    def _run(self):
        try:
            if not _is_safe_url(self.api_url):
                raise ValueError(tr("err.bad_url"))
            req = urllib.request.Request(
                self.api_url,
                headers={
                    "User-Agent": f"MetallographicStitcher/{self.current_version}",
                    "Accept": "application/vnd.github+json",
                },
            )
            with _SAFE_OPENER.open(req, timeout=self.timeout) as resp:
                if not _is_safe_url(resp.geturl()):
                    raise ValueError(tr("err.bad_redirect"))
                payload = json.loads(resp.read().decode("utf-8"))

            if self._cancelled:
                return
            tag_name = str(payload.get("tag_name", "") or "").strip()
            if is_newer_version(tag_name, self.current_version):
                mode = detect_install_mode()
                asset = select_best_asset(payload.get("assets") or [], mode)
                info = {
                    "tag": tag_name,
                    "title": str(payload.get("name", "") or tag_name),
                    "notes": str(payload.get("body", "") or "").strip(),
                    "html_url": str(payload.get("html_url", "") or RELEASES_PAGE_URL),
                    "install_mode": mode,
                    "asset": asset,
                }
                self._safe_emit(self.update_available, info)
            else:
                self._safe_emit(self.up_to_date, tag_name or self.current_version)
        except Exception as e:
            self._safe_emit(self.check_failed, str(e))


class UpdateDownloadWorker(_DaemonWorkerBase):
    progress = pyqtSignal(int, int)
    finished_ok = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, url, dest_path, expected_sha256="", timeout=20, parent=None):
        super().__init__(parent)
        self.url = str(url)
        self.dest_path = str(dest_path)
        self.expected_sha256 = str(expected_sha256 or "").strip().lower()
        self.timeout = int(timeout)

    def _run(self):
        part_path = self.dest_path + ".part"
        try:
            if not _is_safe_url(self.url):
                raise ValueError(tr("err.bad_url"))
            os.makedirs(os.path.dirname(self.dest_path), exist_ok=True)
            req = urllib.request.Request(
                self.url,
                headers={"User-Agent": f"MetallographicStitcher/{APP_VERSION}"},
            )
            hasher = hashlib.sha256()
            downloaded = 0
            last_emit = 0.0
            with _SAFE_OPENER.open(req, timeout=self.timeout) as resp:
                if not _is_safe_url(resp.geturl()):
                    raise ValueError(tr("err.bad_redirect"))
                total = int(resp.headers.get("Content-Length") or 0)
                with open(part_path, "wb") as f:
                    while True:
                        if self._cancelled:
                            raise InterruptedError(tr("err.cancelled"))
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        f.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if now - last_emit >= 0.05 or (total > 0 and downloaded >= total):
                            last_emit = now
                            self._safe_emit(self.progress, downloaded, total)

            if self._cancelled:
                raise InterruptedError(tr("err.cancelled"))

            if total > 0 and downloaded != total:
                raise RuntimeError(tr("err.dl_incomplete", done=downloaded, total=total))

            if self.expected_sha256:
                actual = hasher.hexdigest().lower()
                if actual != self.expected_sha256:
                    raise RuntimeError(tr("err.upd_sha_fail"))

            os.replace(part_path, self.dest_path)
            self._safe_emit(self.finished_ok, self.dest_path)
        except Exception as e:
            try:
                if os.path.isfile(part_path):
                    os.remove(part_path)
            except Exception:
                pass
            if self._cancelled:
                dl_dir = os.path.dirname(self.dest_path)
                if os.path.basename(dl_dir).startswith("ms_dl_"):
                    shutil.rmtree(dl_dir, ignore_errors=True)
            self._safe_emit(self.failed, str(e))


def _find_extracted_app_dir(extract_root, exe_name):
    for root, _, files in os.walk(extract_root):
        for fn in files:
            if fn.lower() == exe_name.lower():
                return root
    return None


def _ps_quote(s):
    return "'" + str(s).replace("'", "''") + "'"


def launch_update_and_prepare_exit(downloaded_path, install_mode, target_exe=None, current_pid=None, parent_pid=None):
    """
    Stage a UTF-8 PowerShell update helper in %TEMP% and launch it detached so the app can exit
    and be cleanly replaced/restarted (supports arbitrary Unicode/Chinese paths).
    """
    downloaded_path = os.path.abspath(downloaded_path)
    dl_dir = os.path.dirname(downloaded_path)
    clean_dl_dir = os.path.basename(dl_dir).startswith("ms_dl_")
    target_exe = os.path.abspath(target_exe or sys.executable)
    target_dir = os.path.dirname(target_exe)
    exe_name = os.path.basename(target_exe)
    pid = int(current_pid if current_pid is not None else os.getpid())
    if parent_pid is not None:
        ppid = int(parent_pid)
    elif current_pid is None:
        ppid = int(os.getppid())
    else:
        ppid = 0

    staging = tempfile.mkdtemp(prefix="ms_update_")
    ps1_path = os.path.join(staging, "apply_update.ps1")

    try:
        lines = [
            f"$pidToWait = {pid}",
            "$deadline = (Get-Date).AddSeconds(30)",
            "while ((Get-Date) -lt $deadline) {",
            "    if (-not (Get-Process -Id $pidToWait -ErrorAction SilentlyContinue)) { break }",
            "    Start-Sleep -Milliseconds 300",
            "}",
        ]
        if install_mode == "singlefile" and ppid > 0:
            lines.extend([
                f"$ppidToWait = {ppid}",
                "$pp = Get-Process -Id $ppidToWait -ErrorAction SilentlyContinue",
                f"if ($pp -and ($pp.Path -ieq {_ps_quote(target_exe)})) {{",
                "    $pdeadline = (Get-Date).AddSeconds(20)",
                "    while ((Get-Date) -lt $pdeadline) {",
                "        if (-not (Get-Process -Id $ppidToWait -ErrorAction SilentlyContinue)) { break }",
                "        Start-Sleep -Milliseconds 250",
                "    }",
                "}",
            ])
        lines.append("Start-Sleep -Milliseconds 250")

        low_dl = downloaded_path.lower()
        if install_mode == "setup" and low_dl.endswith(".exe"):
            dir_arg = f'/DIR="{target_dir}"'
            lines.extend([
                f"$proc = Start-Process -FilePath {_ps_quote(downloaded_path)} -ArgumentList '/SILENT','/NORESTART',{_ps_quote(dir_arg)} -Wait -PassThru",
                "if ($proc -and $proc.ExitCode -eq 0) {",
                f"    if (Test-Path -LiteralPath {_ps_quote(target_exe)}) {{ Start-Process -FilePath {_ps_quote(target_exe)} }}",
                "}",
            ])
        elif install_mode == "singlefile" and low_dl.endswith(".exe"):
            tmp_new = target_exe + ".new"
            lines.extend([
                "$ok = $false",
                f"$tmpNew = {_ps_quote(tmp_new)}",
                "try {",
                f"    Copy-Item -LiteralPath {_ps_quote(downloaded_path)} -Destination $tmpNew -Force -ErrorAction Stop",
                "    for ($i = 0; $i -lt 20; $i++) {",
                "        try {",
                f"            Move-Item -LiteralPath $tmpNew -Destination {_ps_quote(target_exe)} -Force -ErrorAction Stop",
                "            $ok = $true",
                "            break",
                "        } catch {",
                "            Start-Sleep -Milliseconds 500",
                "        }",
                "    }",
                "} catch {}",
                "if (-not $ok) { Remove-Item -LiteralPath $tmpNew -Force -ErrorAction SilentlyContinue }",
                "if ($ok) {",
                f"    if (Test-Path -LiteralPath {_ps_quote(target_exe)}) {{ Start-Process -FilePath {_ps_quote(target_exe)} }}",
                "}",
            ])
        elif install_mode == "portable" and low_dl.endswith(".zip"):
            with zipfile.ZipFile(downloaded_path, "r") as zf:
                names = zf.namelist()
            has_exe = any(os.path.basename(n.rstrip("/\\")).lower() == exe_name.lower() for n in names)
            if not has_exe:
                raise RuntimeError(tr("err.upd_no_exe", name=exe_name))

            extract_dir = os.path.join(staging, "extracted")
            lines.extend([
                "$ok = $false",
                f"$extractDir = {_ps_quote(extract_dir)}",
                "try {",
                "    Add-Type -AssemblyName System.IO.Compression.FileSystem",
                f"    [System.IO.Compression.ZipFile]::ExtractToDirectory({_ps_quote(downloaded_path)}, $extractDir)",
                f"    $exeEntry = Get-ChildItem -LiteralPath $extractDir -Recurse -File | Where-Object {{ $_.Name -ieq {_ps_quote(exe_name)} }} | Select-Object -First 1",
                "    if ($exeEntry) {",
                "        $appRoot = $exeEntry.DirectoryName",
                "        $ok = $true",
                "        $topFiles = Get-ChildItem -LiteralPath $appRoot -File",
                "        foreach ($f in $topFiles) {",
                f"            $dstFile = Join-Path {_ps_quote(target_dir)} $f.Name",
                "            $copied = $false",
                "            for ($i = 0; $i -lt 20; $i++) {",
                "                try {",
                "                    Copy-Item -LiteralPath $f.FullName -Destination $dstFile -Force -ErrorAction Stop",
                "                    $copied = $true",
                "                    break",
                "                } catch {",
                "                    Start-Sleep -Milliseconds 500",
                "                }",
                "            }",
                "            if (-not $copied) { $ok = $false; break }",
                "        }",
                "        if ($ok) {",
                "            $intSrc = Join-Path $appRoot '_internal'",
                f"            $intDst = Join-Path {_ps_quote(target_dir)} '_internal'",
                "            if (Test-Path -LiteralPath $intSrc) {",
                "                & robocopy $intSrc $intDst /MIR /R:5 /W:1 | Out-Null",
                "                if ($LASTEXITCODE -ge 8) { $ok = $false }",
                "            }",
                "        }",
                "    }",
                "} catch { $ok = $false }",
                "if ($ok) {",
                f"    if (Test-Path -LiteralPath {_ps_quote(target_exe)}) {{ Start-Process -FilePath {_ps_quote(target_exe)} }}",
                "}",
            ])
        else:
            raise RuntimeError(tr("err.upd_bad_mode", mode=install_mode))

        lines.append(f"Remove-Item -LiteralPath {_ps_quote(downloaded_path)} -Force -ErrorAction SilentlyContinue")
        if clean_dl_dir:
            lines.append(f"Remove-Item -LiteralPath {_ps_quote(dl_dir)} -Recurse -Force -ErrorAction SilentlyContinue")
        lines.append(f"Remove-Item -LiteralPath {_ps_quote(staging)} -Recurse -Force -ErrorAction SilentlyContinue")

        with open(ps1_path, "w", encoding="utf-8-sig") as f:
            f.write("\r\n".join(lines) + "\r\n")

        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-File", ps1_path],
            creationflags=flags,
            close_fds=True,
        )
        return ps1_path
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


class UpdateDialog(QDialog):
    restart_requested = pyqtSignal()
    ignored_requested = pyqtSignal(str)

    def __init__(self, info, can_restart_cb=None, parent=None):
        super().__init__(parent)
        self.info = dict(info or {})
        self.can_restart_cb = can_restart_cb
        self._dl_worker = None
        self._dl_dir = None
        self._closing = False
        self._launched_update = False

        self.setWindowTitle(tr("upd.title"))
        self.setMinimumWidth(420)
        self.setModal(True)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)

        tag = self.info.get("tag", "")
        asset = self.info.get("asset")
        mode = self.info.get("install_mode", detect_install_mode())
        size_bytes = int(asset.get("size", 0)) if isinstance(asset, dict) else 0
        size_txt = f"{size_bytes / (1024 * 1024):.1f} MB" if size_bytes > 0 else ""

        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        self._lbl_ver = QLabel(f"v{APP_VERSION} → {tag}", self)
        self._lbl_ver.setObjectName("BrandTitle")
        hdr.addWidget(self._lbl_ver)
        hdr.addStretch()
        if size_txt:
            self._lbl_size = QLabel(size_txt, self)
            self._lbl_size.setObjectName("MonoMeta")
            hdr.addWidget(self._lbl_size)
        lay.addLayout(hdr)

        self._notes = QPlainTextEdit()
        self._notes.setReadOnly(True)
        self._notes.setFixedHeight(175)
        self._notes.setPlainText(self.info.get("notes") or tag)
        lay.addWidget(self._notes)

        self._progress = QProgressBar()
        self._progress.setObjectName("SlimProgress")
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setTextVisible(False)
        self._progress.setVisible(False)
        lay.addWidget(self._progress)

        self._lbl_prog = QLabel("")
        self._lbl_prog.setObjectName("MonoMeta")
        self._lbl_prog.setWordWrap(True)
        self._lbl_prog.setVisible(False)
        lay.addWidget(self._lbl_prog)

        can_auto = False
        if isinstance(asset, dict) and asset.get("url") and mode != "source":
            exe_dir = os.path.dirname(os.path.abspath(sys.executable))
            can_auto = is_dir_writable(exe_dir)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_ignore = QPushButton(tr("upd.ignore"), self)
        self.btn_ignore.setObjectName("GhostBtn")
        self.btn_ignore.setCursor(Qt.PointingHandCursor)
        self.btn_ignore.clicked.connect(self._on_ignore)

        self.btn_web = QPushButton(tr("upd.web"), self)
        self.btn_web.setObjectName("SecondaryBtn" if can_auto else "PrimaryBtn")
        self.btn_web.setCursor(Qt.PointingHandCursor)
        self.btn_web.clicked.connect(self._on_open_web)

        self.btn_later = QPushButton(tr("upd.later"), self)
        self.btn_later.setObjectName("SecondaryBtn")
        self.btn_later.setCursor(Qt.PointingHandCursor)
        self.btn_later.clicked.connect(self._on_later_or_cancel)

        self.btn_update = QPushButton(tr("upd.now"), self)
        self.btn_update.setObjectName("PrimaryBtn")
        self.btn_update.setCursor(Qt.PointingHandCursor)
        self.btn_update.setVisible(can_auto)
        self.btn_update.setEnabled(can_auto)
        self.btn_update.clicked.connect(self._on_start_update)

        btn_row.addWidget(self.btn_ignore)
        btn_row.addStretch()
        btn_row.addWidget(self.btn_web)
        btn_row.addWidget(self.btn_later)
        if can_auto:
            btn_row.addWidget(self.btn_update)
        lay.addLayout(btn_row)

        self.apply_theme()

    def apply_theme(self):
        t = theme.current
        self.setStyleSheet(theme.build_stylesheet(t))
        theme.enable_windows_titlebar_theme(self.winId(), dark=t["is_dark"])
        self._notes.setStyleSheet(
            f"QPlainTextEdit {{ background-color: {t['BG_SURFACE']}; color: {t['TEXT_PRIMARY']}; "
            f"border: 1px solid {t['BORDER_HAIRLINE']}; border-radius: 6px; padding: 8px; font-size: 12px; }}"
        )

    def _cleanup_dl_dir(self):
        if self._dl_dir and os.path.isdir(self._dl_dir):
            shutil.rmtree(self._dl_dir, ignore_errors=True)
        if not self._dl_dir or not os.path.isdir(self._dl_dir):
            self._dl_dir = None

    def _on_ignore(self):
        tag = self.info.get("tag", "")
        if tag:
            save_ignored_version(tag)
            self.ignored_requested.emit(tag)
        self.reject()

    def _on_open_web(self):
        url = self.info.get("html_url") or RELEASES_PAGE_URL
        if not _is_safe_url(url):
            url = RELEASES_PAGE_URL
        QDesktopServices.openUrl(QUrl(url))

    def _on_later_or_cancel(self):
        self.reject()

    def _on_start_update(self):
        if self.can_restart_cb and not self.can_restart_cb():
            QMessageBox.information(self, tr("upd.busy_title"), tr("upd.busy_body"))
            return
        asset = self.info.get("asset") or {}
        url = asset.get("url", "")
        if not url:
            self._on_open_web()
            return

        self._dl_dir = tempfile.mkdtemp(prefix="ms_dl_")
        raw_name = str(asset.get("name") or "").strip()
        fname = os.path.basename(raw_name) or "update_pkg.bin"
        dest_path = os.path.join(self._dl_dir, fname)

        self._closing = False
        self.btn_update.setEnabled(False)
        self.btn_ignore.setEnabled(False)
        self.btn_later.setText(tr("upd.cancel"))
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)
        self._lbl_prog.setVisible(True)
        self._lbl_prog.setText(tr("upd.connecting"))

        self._dl_worker = UpdateDownloadWorker(
            url=url,
            dest_path=dest_path,
            expected_sha256=asset.get("sha256", ""),
            parent=self,
        )
        self._dl_worker.progress.connect(self._on_dl_progress)
        self._dl_worker.finished_ok.connect(self._on_dl_finished)
        self._dl_worker.failed.connect(self._on_dl_failed)
        self._dl_worker.start()

    def _on_dl_progress(self, done, total):
        if self._closing:
            return
        if total > 0:
            pct = int(max(0, min(100, done * 100 // total)))
            self._progress.setRange(0, 100)
            self._progress.setValue(pct)
            self._lbl_prog.setText(tr("upd.dl_pct", pct=pct, done=done / (1024 * 1024), total=total / (1024 * 1024)))
        else:
            self._progress.setRange(0, 0)
            self._lbl_prog.setText(tr("upd.dl_mb", done=done / (1024 * 1024)))

    def _on_dl_finished(self, local_path):
        if self._closing:
            self._cleanup_dl_dir()
            return
        self._lbl_prog.setText(tr("upd.installing"))
        mode = self.info.get("install_mode", detect_install_mode())
        try:
            launch_update_and_prepare_exit(local_path, mode)
        except Exception as e:
            self._on_dl_failed(str(e))
            return
        self._launched_update = True
        self.accept()
        self.restart_requested.emit()

    def _on_dl_failed(self, err):
        self._cleanup_dl_dir()
        if self._closing:
            return
        self.btn_update.setEnabled(True)
        self.btn_ignore.setEnabled(True)
        self.btn_later.setEnabled(True)
        self.btn_later.setText(tr("upd.later"))
        self._progress.setVisible(False)
        self._lbl_prog.setText(err)
        if "取消" not in err and "cancel" not in err.lower():
            QMessageBox.warning(self, tr("upd.fail_title"), err)

    def reject(self):
        self._closing = True
        if self._dl_worker and self._dl_worker.isRunning():
            self._dl_worker.cancel()
        self._cleanup_dl_dir()
        super().reject()

    def closeEvent(self, event):
        self._closing = True
        if self._dl_worker and self._dl_worker.isRunning():
            self._dl_worker.cancel()
        if not self._launched_update:
            self._cleanup_dl_dir()
        super().closeEvent(event)
