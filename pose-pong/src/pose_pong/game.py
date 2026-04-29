import math
from dataclasses import dataclass, replace
from typing import Self

from pose_pong.config import (
    BALL_RADIUS,
    BALL_SPEED_X,
    BALL_SPEED_Y,
    BLOCKER_RADIUS,
    HEIGHT,
    WIDTH,
)
from pose_pong.tracking import Circle, Pose


@dataclass
class Ball:
    x: float
    y: float
    vx: float
    vy: float


@dataclass
class GameState:
    ball: Ball
    score_l: int
    score_r: int
    pose: Pose

    def set_pose(self, pose: Pose) -> Self:
        return replace(self, pose=pose)


def new() -> GameState:
    return GameState(
        ball=Ball(WIDTH / 2, HEIGHT / 2, BALL_SPEED_X, BALL_SPEED_Y),
        score_l=0,
        score_r=0,
        pose=Pose(p1=(), p2=(), players=0),
    )


def update(state: GameState, dt: float) -> GameState:
    state.ball.x += state.ball.vx * dt
    state.ball.y += state.ball.vy * dt

    if state.ball.y - BALL_RADIUS < 0:
        state.ball.y = BALL_RADIUS
        state.ball.vy *= -1
    elif state.ball.y + BALL_RADIUS > HEIGHT:
        state.ball.y = HEIGHT - BALL_RADIUS
        state.ball.vy *= -1

    for c in state.pose.p1:
        if c.visible:
            _reflect(state.ball, c)

    if state.pose.players >= 2:
        for c in state.pose.p2:
            if c.visible:
                _reflect(state.ball, c)

    if state.ball.x < 0:
        state.score_r += 1
        state.ball = Ball(WIDTH / 2, HEIGHT / 2, BALL_SPEED_X, BALL_SPEED_Y)
    elif state.ball.x > WIDTH:
        state.score_l += 1
        state.ball = Ball(WIDTH / 2, HEIGHT / 2, -BALL_SPEED_X, BALL_SPEED_Y)

    return state


def _reflect(ball: Ball, c: Circle) -> None:
    dx = ball.x - c.x
    dy = ball.y - c.y
    r = BALL_RADIUS + BLOCKER_RADIUS
    d2 = dx * dx + dy * dy
    if d2 > r * r:
        return

    d = math.sqrt(max(d2, 1e-6))
    nx, ny = dx / d, dy / d
    ball.x = c.x + nx * r
    ball.y = c.y + ny * r
    dot = ball.vx * nx + ball.vy * ny
    if dot < 0:
        ball.vx -= 2 * dot * nx
        ball.vy -= 2 * dot * ny
        ball.vx *= 1.03
        ball.vy *= 1.03
