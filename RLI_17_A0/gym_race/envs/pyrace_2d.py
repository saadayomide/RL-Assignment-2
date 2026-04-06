import math
import os
from pathlib import Path

import pygame

screen_width = 1500
screen_height = 800
check_point = (
    (1370, 675),
    (1370, 215),
    (935, 465),
    (630, 180),
    (320, 160),
    (130, 675),
    (550, 702),
)

ASSET_DIR = Path(__file__).resolve().parents[2]
TRACK_PATH = ASSET_DIR / "race_track_ie.png"
CAR_PATH = ASSET_DIR / "car.png"
MAX_RADAR_DISTANCE = 200.0
MAX_SPEED = 10.0


class Car:
    def __init__(self, car_file, race_map, pos):
        self.map = race_map
        self.surface = pygame.image.load(str(car_file))
        self.surface = pygame.transform.scale(self.surface, (100, 100))
        self.rotate_surface = self.surface
        self.pos = list(pos)
        self.angle = 0
        self.speed = 0
        self.center = [self.pos[0] + 50, self.pos[1] + 50]
        self.radars = []
        self.is_alive = True
        self.goal = False
        self.distance = 0
        self.time_spent = 0
        self.current_check = 0
        self.prev_distance = 0
        self.cur_distance = 0
        self.check_flag = False
        self.four_points = []
        self.last_action = 0

    def draw(self, screen):
        screen.blit(self.rotate_surface, self.pos)
        self.draw_radar(screen)

    def draw_radar(self, screen):
        for pos, _ in self.radars:
            pygame.draw.line(screen, (0, 255, 0), self.center, pos, 1)
            pygame.draw.circle(screen, (0, 255, 0), pos, 5)

    def pixel_at(self, x, y):
        try:
            return self.map.get_at((x, y))
        except Exception:
            return (255, 255, 255, 255)

    def check_collision(self):
        self.is_alive = True
        for point in self.four_points:
            if self.pixel_at(int(point[0]), int(point[1])) == (255, 255, 255, 255):
                self.is_alive = False
                break

    def check_radar(self, degree):
        length = 0
        x = int(self.center[0] + math.cos(math.radians(360 - (self.angle + degree))) * length)
        y = int(self.center[1] + math.sin(math.radians(360 - (self.angle + degree))) * length)

        while self.pixel_at(x, y) != (255, 255, 255, 255) and length < MAX_RADAR_DISTANCE:
            length += 1
            x = int(self.center[0] + math.cos(math.radians(360 - (self.angle + degree))) * length)
            y = int(self.center[1] + math.sin(math.radians(360 - (self.angle + degree))) * length)

        dist = float(math.sqrt((x - self.center[0]) ** 2 + (y - self.center[1]) ** 2))
        self.radars.append([(x, y), dist])

    def check_checkpoint(self):
        point = check_point[self.current_check]
        self.prev_distance = self.cur_distance
        dist = get_distance(point, self.center)
        if dist < 70:
            self.current_check += 1
            self.prev_distance = 9999
            self.check_flag = True
            if self.current_check >= len(check_point):
                self.current_check = 0
                self.goal = True
            else:
                self.goal = False
        self.cur_distance = dist

    def update(self):
        self.speed -= 0.5
        if self.speed > MAX_SPEED:
            self.speed = MAX_SPEED
        if self.speed < 1:
            self.speed = 1

        self.rotate_surface = self.rot_center(self.surface, self.angle)
        self.pos[0] += math.cos(math.radians(360 - self.angle)) * self.speed
        self.pos[1] += math.sin(math.radians(360 - self.angle)) * self.speed
        self.pos[0] = min(max(self.pos[0], 20), screen_width - 120)
        self.pos[1] = min(max(self.pos[1], 20), screen_height - 120)

        self.distance += self.speed
        self.time_spent += 1
        self.center = [int(self.pos[0]) + 50, int(self.pos[1]) + 50]

        length = 40
        left_top = [
            self.center[0] + math.cos(math.radians(360 - (self.angle + 30))) * length,
            self.center[1] + math.sin(math.radians(360 - (self.angle + 30))) * length,
        ]
        right_top = [
            self.center[0] + math.cos(math.radians(360 - (self.angle + 150))) * length,
            self.center[1] + math.sin(math.radians(360 - (self.angle + 150))) * length,
        ]
        left_bottom = [
            self.center[0] + math.cos(math.radians(360 - (self.angle + 210))) * length,
            self.center[1] + math.sin(math.radians(360 - (self.angle + 210))) * length,
        ]
        right_bottom = [
            self.center[0] + math.cos(math.radians(360 - (self.angle + 330))) * length,
            self.center[1] + math.sin(math.radians(360 - (self.angle + 330))) * length,
        ]
        self.four_points = [left_top, right_top, left_bottom, right_bottom]

    def get_speed_ratio(self):
        return min(max(self.speed / MAX_SPEED, 0.0), 1.0)

    def rot_center(self, image, angle):
        orig_rect = image.get_rect()
        rot_image = pygame.transform.rotate(image, angle)
        rot_rect = orig_rect.copy()
        rot_rect.center = rot_image.get_rect().center
        return rot_image.subsurface(rot_rect).copy()


class PyRace2D:
    def __init__(self, is_render=True, mode=0, action_mode="basic"):
        if not is_render and "SDL_VIDEODRIVER" not in os.environ:
            os.environ["SDL_VIDEODRIVER"] = "dummy"

        pygame.init()
        self.screen = pygame.display.set_mode((screen_width, screen_height))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 30)
        self.map = pygame.image.load(str(TRACK_PATH))
        self.is_render = is_render
        self.mode = mode
        self.game_speed = 0
        self.action_mode = action_mode
        self.cars = []
        self.car = Car(CAR_PATH, self.map, [500, 650])
        self.cars.append(self.car)
        self._refresh_sensors()

    @property
    def action_count(self):
        return 4 if self.action_mode == "improved" else 3

    def _refresh_sensors(self):
        self.car.radars.clear()
        for degree in range(-90, 120, 45):
            self.car.check_radar(degree)

    def action(self, action):
        self.car.last_action = action
        if action == 0:
            self.car.speed += 2
        elif action == 1:
            self.car.angle += 5
        elif action == 2:
            self.car.angle -= 5
        elif action == 3 and self.action_mode == "improved":
            self.car.speed -= 3

        self.car.update()
        self.car.check_collision()
        self.car.check_checkpoint()
        self._refresh_sensors()

    def evaluate(self):
        reward = 0.0
        if not self.car.is_alive:
            reward = -10000.0 + self.car.distance
        elif self.car.goal:
            reward = 10000.0
        return reward

    def is_done(self):
        if not self.car.is_alive or self.car.goal:
            self.car.current_check = 0
            self.car.distance = 0
            return True
        return False

    def observe(self, continuous=False):
        ret = [0.0] * 5
        for i, radar in enumerate(self.car.radars):
            ret[i] = radar[1] if continuous else int(radar[1] / 20)
        return ret

    def normalized_radars(self):
        return [min(r / MAX_RADAR_DISTANCE, 1.0) for r in self.observe(continuous=True)]

    def distance_to_next_checkpoint(self):
        return get_distance(check_point[self.car.current_check], self.car.center)

    def heading_error(self):
        target = check_point[self.car.current_check]
        dx = target[0] - self.car.center[0]
        dy = target[1] - self.car.center[1]
        target_angle = math.degrees(math.atan2(-dy, dx)) % 360
        car_heading = (360 - self.car.angle) % 360
        error = (target_angle - car_heading + 540) % 360 - 180
        return error / 180.0

    def progress_ratio(self):
        return self.car.current_check / float(len(check_point))

    def track_risk(self):
        radars = self.normalized_radars()
        return 1.0 - max(min(radars[2], 1.0), 0.0)

    def snapshot(self):
        return {
            "dist": float(self.car.distance),
            "check": int(self.car.current_check),
            "crash": not self.car.is_alive,
            "speed": float(self.car.speed),
            "speed_ratio": float(self.car.get_speed_ratio()),
            "progress": float(self.progress_ratio()),
            "lap_complete": bool(self.car.goal),
            "distance_to_next_checkpoint": float(self.distance_to_next_checkpoint()),
            "heading_error": float(self.heading_error()),
            "radars": list(self.observe()),
            "continuous_radars": list(self.observe(continuous=True)),
            "normalized_radars": list(self.normalized_radars()),
            "center_x": float(self.car.center[0]),
            "center_y": float(self.car.center[1]),
            "track_risk": float(self.track_risk()),
            "last_action": int(self.car.last_action),
        }

    def view_(self, msgs=None):
        msgs = msgs or []
        for event in pygame.event.get():
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_m, pygame.K_p):
                    self.mode = (self.mode + 1) % 3
                elif event.key == pygame.K_q:
                    raise SystemExit

        self.screen.blit(self.map, (0, 0))
        if self.mode == 1:
            self.screen.fill((0, 0, 0))

        pygame.draw.circle(self.screen, (255, 255, 0), check_point[self.car.current_check], 70, 1)
        for car in self.cars:
            if car.is_alive:
                car.draw(self.screen)

        for idx, msg in enumerate(msgs):
            label = pygame.font.SysFont("impact", 20).render(msg, True, (0, 0, 0))
            self.screen.blit(label, (1055, 290 + idx * 25))

        text = self.font.render("Press 'm' to change view mode", True, (255, 255, 0))
        self.screen.blit(text, (750, 0))
        pygame.display.flip()
        self.clock.tick(self.game_speed)


def get_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
