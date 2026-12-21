import math
import time
from collections import deque

import pygame

# Размеры окна в пикселях
WINDOW_WIDTH = 1100
WINDOW_HEIGHT = 700
SCENE_WIDTH = 800

# Масштаб: сколько пикселей соответствует одному метру.
PIXELS_PER_METER = 100

# Физическое время: 120 шагов симуляции в секунду.
TIME_STEP = 1.0 / 120.0
RENDER_FPS = 60

# Гравитация направлена вниз: ось Y на экране растёт вниз.
GRAVITY = pygame.Vector2(0.0, 9.81)

# Параметры верёвки.
SEGMENT_COUNT = 24
POINT_MASS = 0.10             # кг
INITIAL_LOAD_MASS = 1.0       # кг
INITIAL_ROPE_LENGTH = 3.0     # м
MIN_ROPE_LENGTH = 1.5         # м
MAX_ROPE_LENGTH = 4.5         # м
INITIAL_ITERATIONS = 20

# Радиусы объектов в метрах.
ROPE_RADIUS = 0.025
LOAD_RADIUS = 0.18

# Окружающая сцена в метрах.
FLOOR_Y = 6.25
OBSTACLE_CENTER = pygame.Vector2(4.2, 4.8)
OBSTACLE_RADIUS = 0.65

TARGET_LEFT = 6.3
TARGET_RIGHT = 7.5

# Скорости управления.
ANCHOR_SPEED = 2.0            # м/с
ROPE_LENGTH_SPEED = 0.8       # м/с

# Упрощённое сопротивление движению.
# Это не точная модель воздуха, а выбранное затухание.
DAMPING_PER_SECOND = 0.12

# Цвета.
BACKGROUND = (235, 241, 246)
PANEL_COLOR = (30, 39, 51)
FLOOR_COLOR = (83, 97, 105)
ROPE_COLOR = (36, 104, 144)
POINT_COLOR = (44, 132, 179)
LOAD_COLOR = (232, 145, 56)
ANCHOR_COLOR = (220, 83, 76)
OBSTACLE_COLOR = (107, 115, 126)
TARGET_COLOR = (93, 185, 120)
TEXT_COLOR = (235, 239, 244)
SUBTEXT_COLOR = (180, 195, 208)
SUCCESS_COLOR = (130, 230, 158)


def clamp(value, minimum, maximum):
    """Ограничить число заданным диапазоном."""
    return max(minimum, min(value, maximum))


def to_screen(position):
    """Перевести координаты из метров в пиксели."""
    return (
        round(position.x * PIXELS_PER_METER),
        round(position.y * PIXELS_PER_METER),
    )


class Point:
    def __init__(self, position, mass, fixed=False):
        self.position = pygame.Vector2(position)
        self.old_position = pygame.Vector2(position)
        self.velocity = pygame.Vector2(0.0, 0.0)

        self.mass = mass
        self.fixed = fixed
        self.radius = ROPE_RADIUS

    @property
    def inverse_mass(self):
        """
        Обратная масса нужна для распределения коррекций.

        Для закреплённой точки она равна нулю:
        ограничения не должны сдвигать крепление.
        """
        if self.fixed:
            return 0.0

        return 1.0 / self.mass


class RopeSimulation:
    def __init__(self):
        self.rope_length = INITIAL_ROPE_LENGTH
        self.iterations = INITIAL_ITERATIONS
        self.load_mass = INITIAL_LOAD_MASS
        self.load_enabled = True

        self.anchor_position = pygame.Vector2(2.0, 1.0)
        self.points = []

        # Последние замеры времени одного физического шага.
        self.step_times = deque(maxlen=120)

        self.reset()

    @property
    def segment_length(self):
        """Заданная длина одного сегмента в метрах."""
        return self.rope_length / SEGMENT_COUNT

    def reset(self):
        """Создает верёвку заново."""
        self.anchor_position = pygame.Vector2(2.0, 1.0)
        self.points = []

        for index in range(SEGMENT_COUNT + 1):
            position = self.anchor_position + pygame.Vector2(
                0.0,
                index * self.segment_length,
            )

            point = Point(
                position=position,
                mass=POINT_MASS,
                fixed=(index == 0),
            )

            self.points.append(point)

        self.update_end_point()
        self.step_times.clear()

    def update_end_point(self):
        """Настроить последнюю точку как груз или свободный конец."""
        end = self.points[-1]

        if self.load_enabled:
            end.mass = self.load_mass
            end.radius = LOAD_RADIUS
        else:
            end.mass = POINT_MASS
            end.radius = ROPE_RADIUS

    def move_anchor(self, direction, dt):
        """Переместить точку крепления по команде пользователя."""
        if direction.length_squared() > 0:
            direction = direction.normalize()

        self.anchor_position += direction * ANCHOR_SPEED * dt

        # Не выпускаем крепление за пределы рабочей области.
        self.anchor_position.x = clamp(self.anchor_position.x, 0.2, 7.8)
        self.anchor_position.y = clamp(self.anchor_position.y, 0.2, 3.0)

    def change_rope_length(self, direction, dt):
        """Плавно менять общую заданную длину верёвки."""
        self.rope_length += direction * ROPE_LENGTH_SPEED * dt
        self.rope_length = clamp(
            self.rope_length,
            MIN_ROPE_LENGTH,
            MAX_ROPE_LENGTH,
        )

    def predict_positions(self, dt):
        """Предсказать новые положения свободных точек."""
        damping = math.exp(-DAMPING_PER_SECOND * dt)

        for point in self.points:
            point.old_position = point.position.copy()

            if point.fixed:
                point.position = self.anchor_position.copy()
                continue

            point.velocity += GRAVITY * dt
            point.velocity *= damping
            point.position += point.velocity * dt

    def solve_distance_constraints(self):
        """Исправить длины соседних сегментов.
        Коррекция распределяется пропорционально обратным массам."""
        target_length = self.segment_length

        for index in range(SEGMENT_COUNT):
            first = self.points[index]
            second = self.points[index + 1]

            delta = second.position - first.position
            distance = delta.length()

            if distance < 1e-10:
                continue

            first_weight = first.inverse_mass
            second_weight = second.inverse_mass
            total_weight = first_weight + second_weight

            if total_weight == 0:
                continue

            error = distance - target_length
            direction = delta / distance

            first.position += direction * error * (
                first_weight / total_weight
            )
            second.position -= direction * error * (
                second_weight / total_weight
            )

    def solve_floor_collisions(self):
        """Не позволять свободным точкам уходить ниже пола."""
        for point in self.points:
            if point.fixed:
                continue

            lowest_allowed_y = FLOOR_Y - point.radius

            if point.position.y > lowest_allowed_y:
                point.position.y = lowest_allowed_y

    def solve_point_obstacle_collisions(self):
        """Выталкивать точки и груз из круглого препятствия."""
        for point in self.points:
            if point.fixed:
                continue

            delta = point.position - OBSTACLE_CENTER
            distance = delta.length()
            minimum_distance = OBSTACLE_RADIUS + point.radius

            if distance >= minimum_distance:
                continue

            if distance < 1e-10:
                normal = pygame.Vector2(0.0, -1.0)
            else:
                normal = delta / distance

            point.position = (
                OBSTACLE_CENTER + normal * minimum_distance
            )

    def solve_segment_obstacle_collisions(self):
        """Приближённо выталкивает сегменты верёвки из круга."""
        required_distance = OBSTACLE_RADIUS + ROPE_RADIUS

        for index in range(SEGMENT_COUNT):
            first = self.points[index]
            second = self.points[index + 1]

            segment = second.position - first.position
            length_squared = segment.length_squared()

            if length_squared < 1e-12:
                continue

            # t определяет ближайшую точку на отрезке:
            # t=0 — первый конец, t=1 — второй конец.
            t = (
                (OBSTACLE_CENTER - first.position).dot(segment)
                / length_squared
            )
            t = clamp(t, 0.0, 1.0)

            closest = first.position + segment * t
            delta = closest - OBSTACLE_CENTER
            distance = delta.length()

            if distance >= required_distance:
                continue

            if distance < 1e-10:
                # Если ближайшая точка оказалась точно в центре,
                # выбираем направление перпендикулярно сегменту.
                normal = pygame.Vector2(-segment.y, segment.x)
                normal = normal.normalize()
            else:
                normal = delta / distance

            penetration = required_distance - distance

            first_factor = 1.0 - t
            second_factor = t

            first_weight = first.inverse_mass
            second_weight = second.inverse_mass

            denominator = (
                first_weight * first_factor * first_factor
                + second_weight * second_factor * second_factor
            )

            if denominator < 1e-12:
                continue

            first.position += (
                normal
                * penetration
                * first_weight
                * first_factor
                / denominator
            )

            second.position += (
                normal
                * penetration
                * second_weight
                * second_factor
                / denominator
            )

    def update_velocities(self, dt):
        """После исправления положений пересчитать скорости."""
        for point in self.points:
            point.velocity = (
                point.position - point.old_position
            ) / dt

    def step(self, dt):
        """Выполнить один шаг физики и измерить его длительность."""
        start_time = time.perf_counter()

        self.predict_positions(dt)

        for _ in range(self.iterations):
            self.solve_distance_constraints()
            self.solve_point_obstacle_collisions()
            self.solve_segment_obstacle_collisions()
            self.solve_floor_collisions()

        self.update_velocities(dt)

        elapsed = time.perf_counter() - start_time
        self.step_times.append(elapsed)

    def max_relative_length_error(self):
        """Максимальная относительная ошибка длины сегмента.
        Возвращаемое значение: 0.01 означает ошибку 1%."""
        target = self.segment_length
        max_error = 0.0

        for index in range(SEGMENT_COUNT):
            first = self.points[index]
            second = self.points[index + 1]

            actual = first.position.distance_to(second.position)
            relative_error = abs(actual - target) / target

            max_error = max(max_error, relative_error)

        return max_error

    def average_step_time_ms(self):
        """Среднее время одного физического шага в миллисекундах."""
        if not self.step_times:
            return 0.0

        return sum(self.step_times) / len(self.step_times) * 1000.0

    def cargo_delivered(self):
        """Простое Условие доставки."""
        if not self.load_enabled:
            return False

        cargo = self.points[-1]
        on_floor = cargo.position.y >= FLOOR_Y - cargo.radius - 0.03
        inside_target = TARGET_LEFT <= cargo.position.x <= TARGET_RIGHT
        moving_slowly = cargo.velocity.length() < 0.35

        return on_floor and inside_target and moving_slowly


def draw_text(surface, font, text, position, color=TEXT_COLOR):
    image = font.render(text, True, color)
    surface.blit(image, position)


def draw_scene(screen, simulation):
    """Нарисовать физическую сцену."""
    screen.fill(BACKGROUND)

    # Целевая зона.
    target_left_px = round(TARGET_LEFT * PIXELS_PER_METER)
    target_width_px = round(
        (TARGET_RIGHT - TARGET_LEFT) * PIXELS_PER_METER
    )
    floor_px = round(FLOOR_Y * PIXELS_PER_METER)

    pygame.draw.rect(
        screen,
        TARGET_COLOR,
        (
            target_left_px,
            floor_px - 8,
            target_width_px,
            8,
        ),
    )

    # Пол.
    pygame.draw.rect(
        screen,
        FLOOR_COLOR,
        (0, floor_px, SCENE_WIDTH, WINDOW_HEIGHT - floor_px),
    )

    # Круглое препятствие.
    pygame.draw.circle(
        screen,
        OBSTACLE_COLOR,
        to_screen(OBSTACLE_CENTER),
        round(OBSTACLE_RADIUS * PIXELS_PER_METER),
    )

    # Сегменты верёвки.
    for index in range(SEGMENT_COUNT):
        start = to_screen(simulation.points[index].position)
        end = to_screen(simulation.points[index + 1].position)

        pygame.draw.line(screen, ROPE_COLOR, start, end, 4)

    # Точки верёвки.
    for point in simulation.points[1:-1]:
        pygame.draw.circle(
            screen,
            POINT_COLOR,
            to_screen(point.position),
            3,
        )

    # Крепление.
    pygame.draw.circle(
        screen,
        ANCHOR_COLOR,
        to_screen(simulation.points[0].position),
        8,
    )

    # Груз или свободный конец.
    end = simulation.points[-1]

    if simulation.load_enabled:
        radius = round(LOAD_RADIUS * PIXELS_PER_METER)
        color = LOAD_COLOR
    else:
        radius = 5
        color = POINT_COLOR

    pygame.draw.circle(screen, color, to_screen(end.position), radius)


def draw_panel(screen, simulation, font, small_font):
    """Показать параметры и подсказки по управлению."""
    pygame.draw.rect(
        screen,
        PANEL_COLOR,
        (SCENE_WIDTH, 0, WINDOW_WIDTH - SCENE_WIDTH, WINDOW_HEIGHT),
    )

    x = SCENE_WIDTH + 18
    y = 20
    line_height = 25

    def line(text, color=TEXT_COLOR, spacing=line_height):
        nonlocal y
        draw_text(screen, small_font, text, (x, y), color)
        y += spacing

    draw_text(screen, font, "ROPE SIMULATION", (x, y), TEXT_COLOR)
    y += 42

    line("CONTROLS", SUBTEXT_COLOR)
    line("Arrows / WASD: move anchor")
    line("Q / E: shorten / lengthen")
    line("M: load / free end")
    line("Z / X: decrease / increase mass")
    line("[ / ]: fewer / more iterations")
    line("R: reset scene")
    line("Esc: quit")
    y += 12

    line("PARAMETERS", SUBTEXT_COLOR)
    line(f"Segments: {SEGMENT_COUNT}")
    line(f"Rope length: {simulation.rope_length:.2f} m")
    line(f"Iterations: {simulation.iterations}")

    if simulation.load_enabled:
        line(f"Load mass: {simulation.load_mass:.2f} kg")
    else:
        line("Mode: free end")

    line(f"Time step: 1/{round(1 / TIME_STEP)} s")
    y += 12

    line("MEASUREMENTS", SUBTEXT_COLOR)

    error_percent = simulation.max_relative_length_error() * 100.0
    step_ms = simulation.average_step_time_ms()

    line(f"Max length error: {error_percent:.2f}%")
    line(f"Avg physics step: {step_ms:.3f} ms")
    y += 12

    line("TASK", SUBTEXT_COLOR)
    line("Move the load to the green")
    line("zone and lower it to the floor.")

    if simulation.cargo_delivered():
        y += 16
        line("CARGO DELIVERED!", SUCCESS_COLOR)


def handle_discrete_event(event, simulation):
    """Обработать однократные нажатия клавиш."""
    if event.type != pygame.KEYDOWN:
        return

    if event.key == pygame.K_m:
        simulation.load_enabled = not simulation.load_enabled
        simulation.update_end_point()

    elif event.key == pygame.K_z:
        simulation.load_mass = max(
            0.1,
            round(simulation.load_mass - 0.2, 2),
        )
        simulation.update_end_point()

    elif event.key == pygame.K_x:
        simulation.load_mass = min(
            5.0,
            round(simulation.load_mass + 0.2, 2),
        )
        simulation.update_end_point()

    elif event.key == pygame.K_LEFTBRACKET:
        simulation.iterations = max(1, simulation.iterations - 5)
        simulation.step_times.clear()

    elif event.key == pygame.K_RIGHTBRACKET:
        simulation.iterations = min(100, simulation.iterations + 5)
        simulation.step_times.clear()

    elif event.key == pygame.K_r:
        simulation.reset()


def get_movement_direction(keys):
    """Получить направление движения крепления."""
    direction = pygame.Vector2(0.0, 0.0)

    if keys[pygame.K_LEFT] or keys[pygame.K_a]:
        direction.x -= 1.0

    if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
        direction.x += 1.0

    if keys[pygame.K_UP] or keys[pygame.K_w]:
        direction.y -= 1.0

    if keys[pygame.K_DOWN] or keys[pygame.K_s]:
        direction.y += 1.0

    return direction


def get_length_direction(keys):
    """Q укорачивает верёвку, E удлиняет."""
    direction = 0.0

    if keys[pygame.K_q]:
        direction -= 1.0

    if keys[pygame.K_e]:
        direction += 1.0

    return direction


def main():
    pygame.init()

    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("PBD Rope: Cargo Delivery")

    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 22, bold=True)
    small_font = pygame.font.SysFont("consolas", 16)

    simulation = RopeSimulation()

    # Накопитель позволяет использовать фиксированный физический шаг,
    # независимо от частоты отрисовки кадров.
    accumulator = 0.0
    running = True

    while running:
        frame_time = clock.tick(RENDER_FPS) / 1000.0

        # Ограничиваем большой скачок времени
        frame_time = min(frame_time, 0.1)
        accumulator += frame_time

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                else:
                    handle_discrete_event(event, simulation)

        keys = pygame.key.get_pressed()

        while accumulator >= TIME_STEP:
            movement = get_movement_direction(keys)
            length_direction = get_length_direction(keys)

            simulation.move_anchor(movement, TIME_STEP)
            simulation.change_rope_length(length_direction, TIME_STEP)
            simulation.step(TIME_STEP)

            accumulator -= TIME_STEP

        draw_scene(screen, simulation)
        draw_panel(screen, simulation, font, small_font)

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()