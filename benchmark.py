import math

from main import RopeSimulation


def experiment(iterations, mass, steps_per_second):
    # Создаём симуляцию и задаём параметры опыта.
    simulation = RopeSimulation()
    simulation.iterations = iterations
    simulation.load_mass = mass
    simulation.load_enabled = True
    simulation.reset()

    duration = 5.0  # секунд симуляции
    dt = 1.0 / steps_per_second
    step_count = int(duration * steps_per_second)

    initial_x = simulation.points[-1].position.x

    max_error = 0.0
    max_displacement = 0.0
    total_step_time = 0.0

    for step in range(step_count):
        simulated_time = (step + 1) * dt

        # Крепление плавно движется влево и вправо.
        simulation.anchor_position.x = (
            2.0 + 0.35 * math.sin(2.0 * math.pi * simulated_time / 2.0)
        )

        simulation.step(dt)

        # Ищем наибольшую ошибку за весь опыт.
        error = simulation.max_relative_length_error()
        max_error = max(max_error, error)

        # Ищем наибольшее горизонтальное отклонение груза.
        cargo_x = simulation.points[-1].position.x
        displacement = abs(cargo_x - initial_x)
        max_displacement = max(max_displacement, displacement)

        # step() уже измеряет своё время и сохраняет его в очередь.
        total_step_time += simulation.step_times[-1]

    average_step_ms = total_step_time / step_count * 1000

    print(
        f"Итерации: {iterations:2} | "
        f"Масса: {mass:3.1f} кг | "
        f"Шаг: 1/{steps_per_second:3} с | "
        f"Ошибка: {max_error * 100:6.2f}% | "
        f"Время шага: {average_step_ms:6.3f} мс | "
        f"Отклонение груза: {max_displacement:.3f} м"
    )


print("Опыты по 5 секунд модельного времени\n")

print("1. Сравнение числа итераций:")
for iterations in [5, 20, 50]:
    experiment(iterations, mass=1.0, steps_per_second=120)

print("\n2. Сравнение массы груза:")
for mass in [0.2, 1.0, 3.0]:
    experiment(iterations=20, mass=mass, steps_per_second=120)

print("\n3. Сравнение шага времени:")
for steps in [60, 120, 240]:
    experiment(iterations=20, mass=1.0, steps_per_second=steps)