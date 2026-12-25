"""Install the DynVO target into an official ORB-SLAM3 checkout."""

import logging
import os
import re
import shlex
import subprocess
import sys
from collections import deque
from pathlib import Path
from tempfile import TemporaryFile

ROOT = Path(__file__).resolve().parents[1]
ORB_URL = "https://github.com/UZ-SLAMLab/ORB_SLAM3.git"
ORB_REVISION = "4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4"
PANGOLIN_URL = "https://github.com/stevenlovegrove/Pangolin.git"
PANGOLIN_TAG = "v0.9.2"
logger = logging.getLogger(__name__)


def insert(source, anchor, addition):
    marked = anchor + addition
    if source.count(marked) == 1:
        return source
    if source.count(anchor) != 1:
        raise ValueError(f"Incompatible upstream source near {anchor.strip()!r}")
    return source.replace(anchor, marked, 1)


def install(orb):
    files = {}

    def edit(name, transformation):
        path = orb / name
        try:
            files[path] = transformation(path.read_text())
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error

    def frame(source):
        # This anchor belongs to the RGB-D constructor rather than the stereo or mono path.
        start = source.index("Frame::Frame(const cv::Mat &imGray, const cv::Mat &imDepth,")
        end = source.index("ComputeStereoFromRGBD(imDepth);", start)
        section = source[start:end]
        hook = "    dynvo::SelectFeatures(mvKeys, mDescriptors);\n    N = mvKeys.size();"
        if hook not in section:
            if section.count("    N = mvKeys.size();") != 1:
                raise ValueError("Unexpected RGB-D frame layout")
            section = section.replace("    N = mvKeys.size();", hook)
            source = source[:start] + section + source[end:]
        return insert(source, '#include "Frame.h"\n', '#include "DynVOFrontend.h"\n')

    def tracking(source):
        for method in ("CreateMapInAtlas", "ResetActiveMap", "Reset"):
            match = re.search(rf"void Tracking::{method}\([^\n]*\)\n\{{\n", source)
            if not match:
                raise ValueError(f"Missing tracking reset point {method}")
            source = insert(source, match[0], "    dynvo::RecordRestart();\n")
        return insert(source, '#include "Tracking.h"\n', '#include "DynVOFrontend.h"\n')

    edit("src/Frame.cc", frame)
    edit("src/Tracking.cc", tracking)
    # Before C++17, incrementing a bool as a statement was equivalent to assigning true.
    edit("src/LoopClosing.cc", lambda source: source.replace("mnFullBAIdx++;", "mnFullBAIdx = true;"))
    edit("include/System.h", lambda source: insert(
        source, "    void Shutdown();\n",
        """    // DynVO's headless runner waits for both workers after Shutdown().
    void DynVOJoinWorkers() {
        if (mptLocalMapping->joinable()) mptLocalMapping->join();
        if (mptLoopClosing->joinable()) mptLoopClosing->join();
    }
""",
    ))
    def cmake_project(source):
        output = 'set_target_properties(dynvo_rgbd PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")\n'
        source = insert(source, "target_link_libraries(rgbd_tum ${PROJECT_NAME})\n", """
target_sources(${PROJECT_NAME} PRIVATE src/DynVOFrontend.cc)
add_executable(dynvo_rgbd Examples/RGB-D/dynvo_rgbd.cc)
target_link_libraries(dynvo_rgbd ${PROJECT_NAME})
""" + output)
        return insert(source, output, """
if(DYNVO_SYSTEM_LIBSTDCXX_DIR)
  target_link_directories(${PROJECT_NAME} PUBLIC "${DYNVO_SYSTEM_LIBSTDCXX_DIR}")
endif()
""")

    edit("CMakeLists.txt", cmake_project)
    overlay = {
        "DynVOFrontend.h": "include/DynVOFrontend.h",
        "DynVOFrontend.cc": "src/DynVOFrontend.cc",
        "dynvo_rgbd.cc": "Examples/RGB-D/dynvo_rgbd.cc",
    }
    for original, destination in overlay.items():
        files[orb / destination] = (ROOT / "native" / original).read_text()
    for path, contents in files.items():
        if not path.is_file() or path.read_text() != contents:
            path.write_text(contents)


def build(orb, pangolin, jobs, install_only=False, *, verbose=True):
    def run(*args, **kwargs):
        command = [str(arg) for arg in args]
        logger.info("Running %s", shlex.join(command))
        if verbose:
            subprocess.run(command, check=True, **kwargs)
            return
        with TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as output:
            result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, **kwargs)
            if result.returncode:
                output.seek(0)
                sys.stderr.writelines(deque(output, maxlen=30))
                result.check_returncode()

    if install_only:
        install(orb)
        print(f"DynVO source hooks installed in {orb}")
        return
    if not (orb / "CMakeLists.txt").is_file():
        orb.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", ORB_URL, orb)
        run("git", "-C", orb, "checkout", "--detach", ORB_REVISION)
    if not (pangolin / "CMakeLists.txt").is_file():
        pangolin.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "--recurse-submodules", "--branch", PANGOLIN_TAG, PANGOLIN_URL, pangolin)

    logger.info("Installing DynVO source hooks in %s", orb)
    install(orb)
    env = os.environ.copy()
    env.setdefault("CMAKE_POLICY_VERSION_MINIMUM", "3.5")

    def cmake(*args):
        run("cmake", *args, env=env)

    def configure(source, *options):
        cmake("-S", source, "-B", source / "build", "-DCMAKE_BUILD_TYPE=Release", *options)

    configure(pangolin, "-DBUILD_EXAMPLES=OFF", "-DBUILD_TOOLS=OFF", "-DBUILD_PANGOLIN_PYTHON=OFF")
    cmake("--build", pangolin / "build", "--parallel", jobs)
    dbow = orb / "Thirdparty/DBoW2"
    configure(dbow)
    cmake("--build", dbow / "build", "--parallel", jobs)
    # A cached GCC 13 build can link against Ubuntu's newer system OpenCV only
    # if the linker sees the system GCC runtime before GCC 13's private copy.
    libstdcxx = subprocess.check_output(
        ["g++", "-print-file-name=libstdc++.so"], text=True, env=env,
    ).strip()
    runtime = Path(libstdcxx)
    configure(orb, f"-DPangolin_DIR={pangolin / 'build'}", "-DCMAKE_CXX_STANDARD=17",
              "-DCMAKE_CXX_STANDARD_REQUIRED=ON", "-DCMAKE_CXX_EXTENSIONS=OFF",
              f"-DDYNVO_SYSTEM_LIBSTDCXX_DIR={runtime.parent if runtime.is_absolute() else ''}")
    cmake("--build", orb / "build", "--target", "g2o", "--parallel", jobs)
    cmake("--build", orb / "build", "--target", "dynvo_rgbd", "--parallel", jobs)
    vocabulary = orb / "Vocabulary"
    if not (vocabulary / "ORBvoc.txt").is_file():
        run("tar", "-xzf", vocabulary / "ORBvoc.txt.tar.gz", "-C", vocabulary)
    revision = subprocess.check_output(["git", "-C", str(orb), "rev-parse", "HEAD"], text=True).strip()
    print(f"Built {orb / 'build/bin/dynvo_rgbd'} (ORB-SLAM3 {revision})")
