#!/usr/bin/env python3
"""Build Skia (static libraries) for the host platform.

Two stages, selected by the first CLI parameter:

    python3 build.py configure [release|debug] [--backend=vulkan|gles|angle-dx11|metal]
    python3 build.py build release|debug [--backend=vulkan|gles|angle-dx11|metal]

  configure: prepare everything, no compilation — fetch the build tools
             (gn, ninja), sync the submodules (git-sync-deps), apply the
             source patches, `gn gen` the ninja build, and record the
             static-lib targets (lib_targets*.txt in the out dir).
             Idempotent; CMake runs it at configure time.
  build:     ninja the static libraries (.a / .lib) of one configured
             configuration. Incremental. CMake runs it at build time as a
             custom command whose OUTPUTs are the libraries themselves, so
             it runs whenever any of them is missing. After changing the
             Skia sources or the GN args, delete the out dir (or run
             `build.py build` directly) to force a rebuild.

--backend selects the GPU backend of the build (each backend is only
buildable on the platform the stack targets; the default is the platform's
own):
    vulkan:     Linux   skia_use_vulkan=true (headless Vulkan) — the
                     default, out dir out/static-{debug,release}
    gles:       Linux   skia_use_gl=true skia_use_egl=true — GLES through
                     the system EGL/Mesa stack, out dir
                     out/static-{debug,release}-gles
    angle-dx11: Windows GL through ANGLE over the D3D11 device (skia_use_gl
                     + skia_use_angle + angle_enable_d3d11) — the default
                     (and only) backend on Windows, out dir
                     out/static-{debug,release}
    metal:      macOS   skia_use_metal=true — the default (and only) backend
                     on macOS, out dir out/static-{debug,release}
A non-default backend gets a -{backend} suffix on the out dir so two builds
of the same configuration never share one (their GN args differ).

The host OS (Linux, macOS or Windows) is detected automatically and the
matching GN args are used:
    Linux  : Vulkan (headless) or GLES (system EGL) per --backend —
             bundled freetype/harfbuzz/icu/webp
    macOS  : Metal   — bundled freetype/harfbuzz/icu/webp
    Windows: GL via ANGLE (statically linked, DirectX11 backend) — bundled
             freetype/harfbuzz/icu/webp/zlib (there is no prefix/ tree)

The whole orchestration is done in Python (no shell, and no grep/sort/cat —
the target filtering is a regex); the fetched tools (gn, ninja) and the
Skia fetch scripts are still launched as subprocesses.

The output goes to out/static-{debug,release} (or
out/static-{debug,release}-<backend> with a non-default --backend), which is
the default SKIA_OUT_DIR of the repo's CMakeLists.txt (it passes the same
--backend through, so both sides agree on the out dir). The link line CMake
generates at configure time is derived from the configure stage's target list
(lib_targets_nodupes.txt): the libraries themselves only exist after the
build stage, so the out dir cannot be globbed at configure time.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Everything is anchored to this script's own location (the skia-world dir),
# so it can be run from any working directory.
WORLD = Path(__file__).resolve().parent
SKIA = WORLD / "skia"

# GPU backend selection (--backend=...). Each backend selects one of Skia's
# GPU stacks in the GN args below and is only buildable on the platform the
# stack targets:
#   vulkan     Linux    headless Vulkan — the default on Linux
#   gles       Linux    GLES through the system EGL/Mesa stack
#   angle-dx11 Windows  GL through ANGLE over the D3D11 device — the default
#                        (and only) backend on Windows
#   metal      macOS    Metal — the default (and only) backend on macOS
# The platform's default backend keeps the historical out dir names; any
# other backend gets a -{backend} suffix so the two builds of the same
# configuration never share an out dir (their GN args differ).
BACKEND_HOSTS = {
    "vulkan": "Linux",
    "gles": "Linux",
    "angle-dx11": "Windows",
    "metal": "Darwin",
}
DEFAULT_BACKENDS = {"Linux": "vulkan", "Windows": "angle-dx11", "Darwin": "metal"}


def out_rel_dir(config: str, backend: str, host: str) -> str:
    """Out dir (relative to WORLD) for one configuration + backend."""
    suffix = "" if backend == DEFAULT_BACKENDS[host] else f"-{backend}"
    return f"out/static-{config}{suffix}"

# Static-lib targets to build and link, straight from `ninja -t targets all`.
# The character class must include digits and underscores: Skia's archive names
# use them (libskunicode_icu.a, libjpeg12.a, libfreetype2.a, ...), and the link
# needs every one of them. The old `lib[a-z]*\.a` grep silently dropped the
# underscore/digit libs, so libskshaper.a's references to SkUnicodes::ICU::Make()
# (in libskunicode_icu.a) and SkUnicode::convertUtf8ToUtf16 (libskunicode_core.a)
# went unresolved at link time. Verified to match exactly the alink targets.
LIB_TARGET_RE = re.compile(r"lib[a-z0-9_]*\.a")

# Windows: every static archive target, not just lib*.lib (ANGLE's are
# translator.lib, preprocessor.lib, ...), minus the *.dll.lib import
# libraries of shared DLLs — a static build never links those. Anchored to
# the start of a `name: rule` line and to the colon right after the name:
# MSVC's autogen objects embed ".lib" mid-token (e.g.
# obj/.../libEGL.libEGL_autogen.obj), and an unanchored match would invent
# target names that do not exist.
WIN_LIB_RE = re.compile(r"(?m)^([^\s:]+\.lib):")


def gn_args(host: str, official: bool, backend: str) -> str:
    """GN args for this host + configuration + backend, as a single
    `--args=` string.

    The base is shared. The backend selects the GPU stack (exactly one):
      vulkan     (Linux)    : headless Vulkan — byte-identical to the old
                               build-linux.*.sh `ARGS` value
      gles       (Linux)    : GLES through the system EGL/Mesa stack
                               (skia_use_gl/egl on, Vulkan off)
      angle-dx11 (Windows)  : GL through ANGLE over the UI layer's D3D11
                               device (skia_use_gl/egl/angle on, Vulkan
                               off) — plus ANGLE's DirectX11 backend and
                               the ESSL/GLSL front end its shaders compile
                               through (angle_enable_gl), and no Null
                               backend
      metal      (macOS)    : Metal
    The host (platform) contributes the rest, independent of the backend:
      Windows   : bundled zlib (there is no local prefix/ tree) and, for
                  the debug build, the static DEBUG CRT (/MTd)
      Linux/macOS: the system zlib from the local prefix/ tree + the prefix
                  include dir
    (The caller has validated that backend targets host — see main().)
    """
    win = host == "Windows"
    # The GL stack: the system EGL loader (Linux gles) or ANGLE (Windows
    # angle-dx11).
    use_gl = backend in ("gles", "angle-dx11")
    args = [
        f"is_official_build={'true' if official else 'false'}",
        "skia_enable_tools=false",
        "skia_use_system_expat=false",
        "skia_use_system_libwebp=false",
        "skia_use_libwebp_decode=true",
        "skia_use_libwebp_encode=true",
        "skia_use_system_libpng=false",
        "skia_use_system_libjpeg_turbo=false",
        # Linux/macOS use the system zlib from the local prefix/ tree;
        # Windows has none — take the bundled one.
        f"skia_use_system_zlib={'false' if win else 'true'}",
        "skia_use_freetype=true",
        "skia_use_system_freetype2=false",
        # The GPU stack: exactly one of GL (through the system EGL loader,
        # or through ANGLE on Windows), Vulkan, Metal.
        f"skia_use_egl={'true' if use_gl else 'false'}",
        f"skia_use_gl={'true' if use_gl else 'false'}",
        f"skia_use_angle={'true' if backend == 'angle-dx11' else 'false'}",
        f"skia_use_vulkan={'true' if backend == 'vulkan' else 'false'}",
        f"skia_use_metal={'true' if backend == 'metal' else 'false'}",
        "skia_use_x11=false",
        "skia_use_fontconfig=false",
        "skia_use_harfbuzz=true",
        "skia_use_system_harfbuzz=false",
        "skia_use_icu=true",
        "skia_use_system_icu=false",
    ]
    if backend == "angle-dx11":
        args += [
            "angle_enable_d3d11=true",
            # The D3D11 backend's shader input is ESSL — keep the GL
            # (ESSL/GLSL front end) enabled.
            "angle_enable_gl=true",
            # Defaults to true outside official builds; a Null backend in
            # the mix would only add dead weight.
            "angle_enable_null=false",
        ]
    if win:
        if not official:
            # <tetris> Static DEBUG CRT (/MTd) for the debug build. No GN
            # arg or ninja rule passes a CRT flag, so cl.exe's default wins
            # — and on this toolchain (VS 2022 17.14 / MSVC 14.44) that is
            # the static *release* CRT: the release libs come out
            # MT_StaticRelease, and a debug build without an explicit flag
            # would too — mismatching the Debug app, which CMake compiles
            # with /MTd (MTd_StaticDebug) → LNK2038 at link. extra_cflags
            # reaches every target — Skia's own and the bundled
            # third-party (ICU, ANGLE, freetype, ...) alike — through
            # Skia's gn/BUILDCONFIG.gn
            # (`default_configs += [ "//gn/skia:extra_flags" ]`), so the
            # whole tree compiles with /MTd. The release build keeps the
            # toolchain default (no extra flags, no rebuild churn).
            args.append('extra_cflags=["/MTd"]')
    if not win:
        args.append('extra_cflags=["-I../../../prefix/include"]')
    return " ".join(args)


def prepare_env() -> dict:
    """Environment for the child processes.

    Python's default CA bundle may be missing: python.org Python on macOS
    ships without one until "Install Certificates.command" has been run
    once, and standalone builds elsewhere can point at a path
    (/etc/ssl/cert.pem) that does not exist on this machine. Without a
    bundle, TLS verification in the fetch steps fails with
    CERTIFICATE_VERIFY_FAILED. If that is the case here, fall back to
    certifi's bundle (and say so), or bail out early with a fix for the
    host we are actually on.
    """
    env = os.environ.copy()
    if os.name == "nt":
        # Windows Python verifies TLS against the system certificate store —
        # there is no CA-bundle dance to do.
        return env
    if "SSL_CERT_FILE" in env or "SSL_CERT_DIR" in env:
        return env
    import ssl

    cafile = ssl.get_default_verify_paths().openssl_cafile
    if cafile and os.path.exists(cafile):
        return env

    # The fix depends on the host: on macOS it is python.org's one-time
    # Install Certificates.command; elsewhere, point SSL_CERT_FILE at a
    # system bundle if one can be found — and use it right away, so no
    # manual export is needed.
    host = platform.system()
    version = "%d.%d" % sys.version_info[:2]
    if host == "Darwin":
        fix = f'"/Applications/Python {version}/Install Certificates.command"'
    else:
        bundle = next(
            (
                p
                for p in (
                    "/etc/ssl/certs/ca-certificates.crt",  # Debian/Ubuntu
                    "/etc/pki/tls/certs/ca-bundle.crt",  # Fedora/RHEL
                    "/etc/ssl/ca-bundle.pem",  # SUSE
                )
                if os.path.exists(p)
            ),
            None,
        )
        fix = (
            f"export SSL_CERT_FILE={bundle}"
            if bundle
            else "export SSL_CERT_FILE=<your system CA bundle>"
        )
        if bundle:
            env["SSL_CERT_FILE"] = bundle
            print(
                f"note: Python has no CA bundle ({cafile} is missing); using "
                f"the system one instead ({bundle}).\n"
                f"      one-time fix: {fix}"
            )
            return env
    try:
        import certifi
    except ImportError:
        print(
            "error: Python cannot verify TLS certificates "
            f"(its default CA bundle {cafile} is missing).\n"
            f"Run once, then retry:\n"
            f"    {fix}\n"
            f"(or: {sys.executable} -m pip install certifi)",
            file=sys.stderr,
        )
        raise SystemExit(2)
    env["SSL_CERT_FILE"] = certifi.where()
    print(
        f"note: Python has no CA bundle ({cafile} is missing); using "
        f"certifi's instead ({certifi.where()}).\n"
        f"      one-time fix: {fix}"
    )
    return env


def find_ninja() -> Path:
    """The ninja to run: the one on PATH (as the old scripts used), or — if
    there isn't one — the exact version bin/fetch-ninja just downloaded into
    the checkout (skia/third_party/ninja/ninja, ninja.exe on Windows)."""
    system = shutil.which("ninja")
    if system:
        return Path(system)
    fetched = SKIA / "third_party" / "ninja" / (
        "ninja.exe" if os.name == "nt" else "ninja"
    )
    if fetched.is_file():
        print(f"note: ninja not on PATH; using the fetched one at {fetched}")
        return fetched
    print(
        f"error: ninja not found (not on PATH, and {fetched} does not exist — "
        "run bin/fetch-ninja first)",
        file=sys.stderr,
    )
    raise SystemExit(2)


# --- Skia BUILD.gn patches: static ANGLE on Windows -------------------------
#
# Two idempotent insertions into Skia's root BUILD.gn. `git submodule update`
# resets the checkout, so build.py re-applies them on every run; the marker
# strings make that a no-op once they are in. Both are guarded by
# `is_win && skia_use_angle` inside the GN file itself, so Linux/macOS
# builds are unaffected. A missing or duplicated anchor is a hard error: the
# Skia revision drifted from what this script expects — update the anchors.
#
# 1. skia_component("skia") gets a dep on ANGLE's `angle_static` group: that
#    is what instantiates ANGLE's targets in the build graph. The component
#    is a complete static lib (set_defaults("component") in Skia's
#    BUILDCONFIG.gn), so the whole ANGLE closure — the libANGLE source set,
#    libEGL/libGLESv2 static libs, translator, preprocessor — is bundled
#    into libskia.lib itself.
ANGLE_DEP_MARKER = "externals/angle2:angle_static"
ANGLE_DEP_ANCHOR = (
    '  if (skia_use_rust_jpeg_decode) {\n'
    '    deps += [ ":jpeg_decode_rust" ]\n'
    '  }'
)
ANGLE_DEP_BLOCK = (
    '\n'
    '  if (is_win && skia_use_angle) {\n'
    '    # <tetris> ANGLE, linked statically into libskia (skia-world build).\n'
    '    deps += [ "//third_party/externals/angle2:angle_static" ]\n'
    '  }'
)

# 2. The gpu source set's EGL branch (skia_use_gl && skia_use_egl, the
#    non-Android one) compiles GrGLMakeEGLInterface.cpp, which includes
#    <EGL/egl.h> and <GLES2/gl2.h> — Skia vendors neither, so take ANGLE's.
#    And define EGLAPI= / GL_APICALL= empty: without them the khronos headers
#    (khrplatform.h) declare the EGL and GL entry points __declspec(dllimport)
#    on _WIN32, which breaks the static link — the GL refs would otherwise be
#    __imp_gl* thunks nothing provides. Same convention as ANGLE's own
#    angle_static_config.
ANGLE_EGL_MARKER = "externals/angle2/include"
ANGLE_EGL_ANCHOR = (
    '          "src/gpu/ganesh/gl/egl/GrGLMakeNativeInterface_egl.cpp",\n'
    '        ]\n'
    '        libs += [ "EGL" ]'
)
#    Plain "=" (not "+="): GN forbids += on a variable that was never
#    assigned in the current scope, and neither include_dirs nor defines is
#    assigned anywhere in the gpu block — nor after this point, so the
#    assignment cannot clobber anything (the optional template forwards both
#    to the source set via "*").
ANGLE_EGL_BLOCK = (
    '\n'
    '        if (is_win && skia_use_angle) {\n'
    '          # <tetris> ANGLE\'s EGL headers + the static-link decoration.\n'
    '          include_dirs = [ "third_party/externals/angle2/include" ]\n'
    '          defines = [ "EGLAPI=", "GL_APICALL=" ]\n'
    '        }'
)


def patch_skia_build() -> None:
    """Apply the two BUILD.gn patches above (idempotent — marker-checked)."""
    build_gn = SKIA / "BUILD.gn"
    if not build_gn.is_file():
        print(
            f"error: {build_gn} not found — is the Skia checkout intact?",
            file=sys.stderr,
        )
        raise SystemExit(2)
    # newline="" — no translation: the anchors are rebuilt for the file's
    # own line endings, so a CRLF checkout is patched in place instead of
    # being rewritten wholesale.
    with open(build_gn, "r", encoding="utf-8", newline="") as f:
        text = f.read()
    nl = "\r\n" if "\r\n" in text else "\n"

    def apply(marker: str, anchor: str, block: str, what: str) -> None:
        nonlocal text
        if marker in text:
            print(f"note: BUILD.gn patch already applied ({what}); skipping")
            return
        a = anchor.replace("\n", nl)
        n = text.count(a)
        if n != 1:
            print(
                f"error: cannot apply the '{what}' patch: its anchor occurs "
                f"{n} times in BUILD.gn (expected exactly 1). The Skia "
                "revision probably drifted from what skia-world/build.py "
                "expects — update the anchors in this script.",
                file=sys.stderr,
            )
            raise SystemExit(2)
        text = text.replace(a, a + block.replace("\n", nl))
        print(f"note: applied BUILD.gn patch ({what})")

    apply(ANGLE_DEP_MARKER, ANGLE_DEP_ANCHOR, ANGLE_DEP_BLOCK, "angle_static dep")
    apply(ANGLE_EGL_MARKER, ANGLE_EGL_ANCHOR, ANGLE_EGL_BLOCK, "ANGLE EGL includes")

    with open(build_gn, "w", encoding="utf-8", newline="") as f:
        f.write(text)


# --- ANGLE source patch: MSVC 14.44 ternary-operator conformance -------------
#
# MSVC 14.44 (VS 2022 17.14) rejects the conditional-operator idiom
#
#     return cond ? f() : ScopedImageDestroy();
#
# (and the member-init form `m(cond ? f() : T())`) when the result type
# has a deleted copy ctor and no move ctor: MSVC 14.44 references the
# deleted copy ctor and fails with C2280 — even though C++17 guaranteed
# copy elision makes the idiom valid and clang / older MSVC accept it
# (verified with a minimal repro on MSVC 19.44, /std:c++17 and
# /std:c++20 alike).
#
# In the current ANGLE revision the three *Destroy RAII guards are
# exactly such types — ScopedImageDestroy, ScopedStreamDestroy,
# ScopedSyncDestroy (angle::NonCopyable, own destructor, no move ctor) —
# and each is used in one return-form ternary in validationEGL.cpp
# (RemoveImageIfValid / RemoveStreamIfValid / RemoveSyncIfValid). All
# three are rewritten to the early-return form the file already uses
# elsewhere (GetThreadSafeDisplayIfValid & co). Semantically identical.
#
# The Scoped*Ref types (ScopedContextRef, ScopedSurfaceRef,
# ScopedSurfaceLockAndRef, ScopedImageRef, ScopedSyncRef,
# ScopedStreamRef) all declare move ctors upstream — several with the
# comment "Needed by MSVC to initialize ScopedLabeledObjectRef::m...Ref
# from a ?: expression" — so their ternaries compile as-is and are not
# patched; that includes the ScopedLabeledObjectRef ctor's member
# inits. (An earlier ANGLE revision carried a fourth patched site, a
# standalone objectType-based ScopedContextRef helper; the ctor above
# replaced it, and ScopedContextRef's move ctor covers the MSVC case.)
#
# Like the BUILD.gn patches above: idempotent per edit (an edit whose `new`
# text is already present is skipped, so a partially patched file
# converges), applied atomically after the dep sync, Windows-only — the
# only host whose toolchain trips on it. A missing or duplicated anchor is
# a hard error.
ANGLE_SRC_REL = Path(
    "third_party/externals/angle2/src/libANGLE/validationEGL.cpp"
)

# (old, new) — each `old` must occur exactly once in the file (unless its
# `new` is already applied). The leading whitespace of the continuation
# lines is part of the anchor.
ANGLE_SRC_EDITS = [
    (
        "    return ValidateDisplay(nullptr, display)\n" + " " * 15
        + "? ScopedImageDestroy(display, display->removeImage(imageID))\n"
        + " " * 15
        + ": ScopedImageDestroy();\n",
        "    if (!ValidateDisplay(nullptr, display))\n"
        "    {\n"
        "        return ScopedImageDestroy();\n"
        "    }\n"
        "\n"
        "    return ScopedImageDestroy(display, display->removeImage(imageID));\n",
    ),
    (
        "    return ValidateDisplay(nullptr, display)\n" + " " * 15
        + "? ScopedStreamDestroy(display, display->removeStream(stream))\n"
        + " " * 15
        + ": ScopedStreamDestroy();\n",
        "    if (!ValidateDisplay(nullptr, display))\n"
        "    {\n"
        "        return ScopedStreamDestroy();\n"
        "    }\n"
        "\n"
        "    return ScopedStreamDestroy(display, display->removeStream(stream));\n",
    ),
    (
        "    return ValidateDisplay(nullptr, display)\n" + " " * 15
        + "? ScopedSyncDestroy(display, display->removeSync(syncID))\n"
        + " " * 15
        + ": ScopedSyncDestroy();\n",
        "    if (!ValidateDisplay(nullptr, display))\n"
        "    {\n"
        "        return ScopedSyncDestroy();\n"
        "    }\n"
        "\n"
        "    return ScopedSyncDestroy(display, display->removeSync(syncID));\n",
    ),
]


def patch_angle_sources() -> None:
    """Rewrite the NonCopyable Scoped* ternaries MSVC 14.44 rejects (above).

    Idempotent per edit: an edit whose `new` text is already in the file is
    skipped, so a partially patched file (or a re-run) converges.
    """
    path = SKIA / ANGLE_SRC_REL
    if not path.is_file():
        print(
            f"error: {path} not found — is the ANGLE checkout intact?",
            file=sys.stderr,
        )
        raise SystemExit(2)
    # newline="" — no translation: the anchors are rebuilt for the file's own
    # line endings, so a CRLF checkout is patched in place instead of being
    # rewritten wholesale (same as patch_skia_build above).
    with open(path, "r", encoding="utf-8", newline="") as f:
        text = f.read()
    nl = "\r\n" if "\r\n" in text else "\n"
    edits = [
        (old.replace("\n", nl), new.replace("\n", nl))
        for old, new in ANGLE_SRC_EDITS
    ]
    missing = [i for i, (_, new) in enumerate(edits) if new not in text]
    if not missing:
        print("note: ANGLE source patch already applied; skipping")
        return
    for i in missing:
        n = text.count(edits[i][0])
        if n != 1:
            print(
                f"error: cannot apply the ANGLE source patch: edit {i + 1}'s "
                f"anchor occurs {n} times in {path.name} (expected exactly "
                "1). The ANGLE revision probably drifted from what "
                "skia-world/build.py expects — update ANGLE_SRC_EDITS.",
                file=sys.stderr,
            )
            raise SystemExit(2)
    for i in missing:
        old, new = edits[i]
        text = text.replace(old, new)
    print(
        f"note: applied ANGLE source patch (MSVC 14.44 ternary conformance; "
        f"{len(missing)}/{len(edits)} edits)"
    )
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def run(cmd, cwd: Path, env: dict, capture: bool = False):
    """Run a command (list form, no shell) with `set -e`-like semantics."""
    cmd = [str(c) for c in cmd]
    print("$ " + " ".join(cmd))
    if capture:
        return subprocess.run(
            cmd, cwd=cwd, env=env, capture_output=True, text=True, check=True
        ).stdout
    subprocess.run(cmd, cwd=cwd, env=env, check=True)
    return None


def prepare_tools(env: dict) -> Path:
    """Fetch the build tools (once per run) and return the ninja to use.

    The fetch scripts run from inside skia/, like the original build. The
    Windows source patches come after the dep sync, which can reset the
    checkouts.
    """
    run([sys.executable, "bin/fetch-gn"], cwd=SKIA, env=env)
    run([sys.executable, "tools/git-sync-deps"], cwd=SKIA, env=env)
    run([sys.executable, "bin/fetch-ninja"], cwd=SKIA, env=env)
    if os.name == "nt":
        patch_skia_build()
        patch_angle_sources()
    return find_ninja()


def configure_one(
    config: str, host: str, env: dict, ninja: Path, backend: str
) -> None:
    """Configure one configuration: `gn gen` the ninja build and record the
    static-lib targets — no compilation.

    The target lists are the configure stage's contract with CMake: the
    build stage and CMake's configure-time link list are both derived from
    them (the libraries themselves only exist after the build stage, so the
    out dir cannot be globbed at configure time).
    """
    out = out_rel_dir(config, backend, host)
    out_dir = WORLD / out
    out_dir.mkdir(parents=True, exist_ok=True)  # mkdir -p ${OUT}
    args = gn_args(host, official=(config == "release"), backend=backend)

    print(
        f"== Skia configure: host={host}  config={config}  "
        f"backend={backend}  out={out} =="
    )

    # Generate the ninja build. --script-executable pins the interpreter gn
    # runs its build scripts (exec_script/action scripts) with: by default gn
    # looks for one on PATH ("python3", then "python"; Windows ignores the
    # scripts' shebangs), and a machine without one there fails `gn gen` with
    #   ERROR Could not find "python3" from dotfile or PATH
    # build.py itself runs under the interpreter CMake found
    # (Python3_EXECUTABLE), so hand that exact binary to gn instead of
    # relying on PATH.
    gn = SKIA / "bin" / ("gn.exe" if os.name == "nt" else "gn")
    run(
        [
            gn,
            "gen",
            f"../{out}",
            f"--args={args}",
            f"--script-executable={sys.executable}",
        ],
        cwd=SKIA,
        env=env,
    )

    # Emit compile_commands.json into the out dir itself, next to the target
    # lists and libraries it describes (one compdb per configured config).
    # The entries are self-contained — ninja -t compdb records an absolute
    # "directory" per entry — so the file's own location doesn't matter.
    compdb = run([ninja, "-C", f"../{out}", "-t", "compdb"], cwd=SKIA, env=env, capture=True)
    (out_dir / "compile_commands.json").write_text(compdb)

    # Collect every static-lib target, dedupe, and record them.
    targets = run(
        [ninja, "-C", f"../{out}", "-t", "targets", "all"],
        cwd=SKIA,
        env=env,
        capture=True,
    )
    if os.name == "nt":
        # Every *.lib target except the *.dll.lib import libs of shared DLLs.
        libs = [
            n[2:] if n.startswith("./") else n
            for m in WIN_LIB_RE.finditer(targets)
            for n in [m.group(1)]
            if not n.endswith(".dll.lib")
        ]
    else:
        libs = LIB_TARGET_RE.findall(targets)
    (out_dir / "lib_targets.txt").write_text("".join(t + "\n" for t in libs))
    unique = sorted(set(libs))
    (out_dir / "lib_targets_nodupes.txt").write_text("".join(t + "\n" for t in unique))
    if not unique:
        print(
            "warning: no static-lib targets matched; the build stage will fall "
            "back to the default ninja target",
            file=sys.stderr,
        )
    print(f"== configured {out} ==")


def build_one(config: str, env: dict, ninja: Path, host: str, backend: str) -> None:
    """Build stage: ninja the static libraries (.a / .lib) of one configured
    configuration. Incremental — every run only does what is out of date."""
    out = out_rel_dir(config, backend, host)
    out_dir = WORLD / out

    print(f"== Skia build: config={config}  backend={backend}  out={out} ==")

    list_path = out_dir / "lib_targets_nodupes.txt"
    if not list_path.is_file():
        print(
            f"error: {out} is not configured — run `python3 build.py configure "
            f"{config} --backend={backend}` first (CMake does this "
            "automatically at configure time).",
            file=sys.stderr,
        )
        raise SystemExit(2)
    libs = [
        line.strip()
        for line in list_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not libs:
        print(
            "warning: the target list is empty; falling back to the default "
            "ninja target",
            file=sys.stderr,
        )
    run([ninja, "-C", f"../{out}"] + libs, cwd=SKIA, env=env)
    print(f"== done: {out_dir} ==")


def parse_backend(args: list) -> tuple:
    """Split the `--backend=vulkan|gles|angle-dx11|metal` option out of
    `args`; return (remaining args, backend) — the backend is None when the
    option is not present."""
    backend = None
    rest = []
    for a in args:
        if a.startswith("--backend="):
            backend = a.split("=", 1)[1]
            if backend not in BACKEND_HOSTS:
                print(
                    f"error: unknown backend {backend!r} "
                    f"(choose from {', '.join(BACKEND_HOSTS)})",
                    file=sys.stderr,
                )
                raise SystemExit(2)
        else:
            rest.append(a)
    return rest, backend


def main() -> int:
    argv = sys.argv[1:]
    if not argv or argv[0] not in ("configure", "build"):
        print(
            "usage: python3 build.py configure [release|debug] "
            "[--backend=vulkan|gles|angle-dx11|metal]\n"
            "       python3 build.py build release|debug "
            "[--backend=vulkan|gles|angle-dx11|metal]",
            file=sys.stderr,
        )
        return 2
    stage = argv[0]
    args, backend = parse_backend(argv[1:])

    if stage == "configure":
        configs = args
        if any(c not in ("release", "debug") for c in configs):
            print(
                "usage: python3 build.py configure [release|debug] "
                "[--backend=vulkan|gles|angle-dx11|metal]",
                file=sys.stderr,
            )
            return 2
        # No config given: configure both, as separate out dirs.
        configs = configs or ["release", "debug"]
    else:
        configs = args
        if len(configs) != 1 or configs[0] not in ("release", "debug"):
            print(
                "usage: python3 build.py build release|debug "
                "[--backend=vulkan|gles|angle-dx11|metal]",
                file=sys.stderr,
            )
            return 2

    host = platform.system()  # "Linux" | "Darwin" | "Windows"
    if host not in ("Linux", "Darwin", "Windows"):
        print(
            f"error: unsupported host {host!r} "
            "(Linux, macOS and Windows are supported)",
            file=sys.stderr,
        )
        return 2

    # The backend defaults to the platform's own; an explicit --backend must
    # target this platform (each backend is only buildable there).
    if backend is None:
        backend = DEFAULT_BACKENDS[host]
    elif BACKEND_HOSTS[backend] != host:
        print(
            f"error: --backend={backend} is a {BACKEND_HOSTS[backend]} backend; "
            f"on {host} the available backends are "
            + ", ".join(b for b, h in BACKEND_HOSTS.items() if h == host)
            + f" (default {DEFAULT_BACKENDS[host]})",
            file=sys.stderr,
        )
        return 2

    if not SKIA.is_dir():
        print(f"error: Skia checkout not found at {SKIA}", file=sys.stderr)
        return 2

    if stage == "configure":
        # Only the configure stage fetches from the network (gn/ninja,
        # git-sync-deps), so only it needs a verifiable TLS setup — fail
        # early, with the fix, if it can't.
        env = prepare_env()
        ninja = prepare_tools(env)
        for config in configs:
            configure_one(config, host, env, ninja, backend)
    else:
        # The build stage is purely local: ninja compiles the already-fetched
        # sources and never touches the network, so it does not run the CA
        # check — a plain environment copy is all it needs.
        env = os.environ.copy()
        ninja = find_ninja()
        for config in configs:
            build_one(config, env, ninja, host, backend)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as e:
        print(
            f"\nerror: command failed ({e.returncode}): "
            f"{' '.join(str(c) for c in e.cmd)}",
            file=sys.stderr,
        )
        sys.exit(e.returncode)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(130)
