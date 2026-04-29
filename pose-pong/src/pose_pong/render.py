from __future__ import annotations

import raylib

from pose_pong.config import BALL_RADIUS, BLOCKER_RADIUS, HEIGHT, WIDTH
from pose_pong.game import GameState


_cam_texture: raylib.Texture | None = None


def open() -> None:
    raylib.InitWindow(WIDTH, HEIGHT, b"Pose Pong")
    raylib.SetTargetFPS(60)


def close() -> None:
    global _cam_texture
    if _cam_texture is not None:
        raylib.UnloadTexture(_cam_texture)
        _cam_texture = None
    raylib.CloseWindow()


def quit() -> bool:
    return bool(raylib.WindowShouldClose())


def _draw_camera_bg(camera_rgb: object | None) -> None:
    global _cam_texture
    if camera_rgb is None:
        return

    if _cam_texture is None:
        image = raylib.GenImageColor(WIDTH, HEIGHT, raylib.BLANK)
        _cam_texture = raylib.LoadTextureFromImage(image)
        raylib.UnloadImage(image)

    data = raylib.ffi.from_buffer(camera_rgb)
    raylib.UpdateTexture(_cam_texture, data)
    raylib.DrawTexture(_cam_texture, 0, 0, raylib.GetColor(0xFFFFFF66))


def draw(state: GameState, camera_rgb: object | None = None) -> None:
    raylib.BeginDrawing()
    raylib.ClearBackground(raylib.GetColor(0x0B1220FF))
    _draw_camera_bg(camera_rgb)

    y = 0
    while y < HEIGHT:
        raylib.DrawRectangle(WIDTH // 2 - 2, y, 4, 14, raylib.GetColor(0x5F6E8AFF))
        y += 28

    for c in state.pose.p1:
        if c.visible:
            raylib.DrawCircleLines(int(c.x), int(c.y), BLOCKER_RADIUS, raylib.GetColor(0xFFC846FF))
            raylib.DrawCircle(int(c.x), int(c.y), 6, raylib.GetColor(0xFFC846FF))

    if state.pose.players >= 2:
        for c in state.pose.p2:
            if c.visible:
                raylib.DrawCircleLines(int(c.x), int(c.y), BLOCKER_RADIUS, raylib.GetColor(0x3C82FFFF))
                raylib.DrawCircle(int(c.x), int(c.y), 6, raylib.GetColor(0x3C82FFFF))

    raylib.DrawCircle(int(state.ball.x), int(state.ball.y), BALL_RADIUS, raylib.GetColor(0xF6E58DFF))

    score = f"{state.score_l} : {state.score_r}".encode()
    raylib.DrawText(score, WIDTH // 2 - 60, 20, 40, raylib.RAYWHITE)

    if state.pose.players == 0:
        status = b"No tracking"
    elif state.pose.players == 1:
        status = b"1 player"
    else:
        status = b"2 players"

    raylib.DrawText(status, 20, 20, 28, raylib.GetColor(0xC7D2FEFF))
    raylib.DrawText(b"Hands only", 20, 52, 20, raylib.GetColor(0x94A3B8FF))
    raylib.EndDrawing()
