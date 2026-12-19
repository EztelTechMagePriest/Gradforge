# Arch toolchain for hosts that are not Linux. On Arch itself, install the same packages with pacman.
FROM archlinux:base-devel
RUN pacman -Syu --noconfirm cmake ninja clang compiler-rt gdb python python-poetry && pacman -Scc --noconfirm
WORKDIR /src
