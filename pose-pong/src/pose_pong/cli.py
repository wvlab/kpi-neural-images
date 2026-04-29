from __future__ import annotations

import time

from pose_pong import game, render, tracking


def main() -> None:
    track = tracking.open()
    render.open()
    state = game.new()

    prev = time.perf_counter()
    try:
        while not render.quit():
            pose = tracking.read(track)
            if pose is not None:
                state = state.set_pose(pose)

            now = time.perf_counter()
            dt = min(now - prev, 1.0 / 20.0)
            prev = now

            state = game.update(state, dt)
            render.draw(state, tracking.latest_frame(track))
    finally:
        tracking.close(track)
        render.close()


if __name__ == "__main__":
    main()
