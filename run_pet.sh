#!/bin/bash
# 电子蜘蛛 · 桌面宠物（树莓派启动脚本）
cd "$(dirname "$0")" || exit 1
export SDL_AUDIODRIVER="${SDL_AUDIODRIVER:-dummy}"
if [ -z "$DISPLAY" ] && [ -z "$WAYLAND_DISPLAY" ]; then
  echo "[spider_pet] 未检测到图形显示（DISPLAY/WAYLAND_DISPLAY 为空）。"
  echo "             请接好触摸屏并登录树莓派桌面后再运行本脚本。"
  echo "             无屏测速可运行："
  echo "             cd ~/spider_pet && SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy python3 _pi_bench_opts.py"
  exit 1
fi
python3 view_pet.py --pi
