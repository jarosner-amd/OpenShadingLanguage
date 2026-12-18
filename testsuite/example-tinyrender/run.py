#!/usr/bin/env python

# Copyright Contributors to the Open Shading Language project.
# SPDX-License-Identifier: BSD-3-Clause
# https://github.com/AcademySoftwareFoundation/OpenShadingLanguage


outputs = [ "out.exr" ]

# Build the Release configuration and keep the program in bin/ with any CMake
# generator. A multi-config generator (Visual Studio, the default on Windows)
# ignores CMAKE_BUILD_TYPE and would otherwise put it in bin/<config>/.
exe = os.path.join("bin", "tinyrender")
command += run_app("cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE=bin data >> build.txt 2>&1", silent=True)
command += run_app("cmake --build . --config Release >> build.txt 2>&1", silent=True)
command += run_app(exe + " >> out.txt")
