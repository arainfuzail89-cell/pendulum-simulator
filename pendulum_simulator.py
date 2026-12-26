import matplotlib
matplotlib.use("QtAgg")

import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button

# ==============================
# INITIAL PARAMETERS
# ==============================

length = 1.0
gravity = 9.81
initial_angle = 60
mass = 1.0
damping = 0.15

dt = 0.02
total_time = 20
time = np.arange(0, total_time, dt)
steps = [0.02, 0.01, 0.005, 0.001]

current_initial_angle = initial_angle

# ==============================
# PHYSICS
# ==============================

def integrate(L, g, start_angle, t, step, damping_value=0.0):
    a = math.radians(start_angle)
    w = 0.0
    k = g / L

    angles = np.zeros(len(t))
    velocities = np.zeros(len(t))

    angles[0] = a

    # Semi-implicit (Euler-Cromer) method:
    # update the velocity first, then use it to update the angle.
    for i in range(len(t) - 1):
        acceleration = -k * math.sin(a) - damping_value * w
        w += acceleration * step
        a += w * step

        angles[i + 1] = a
        velocities[i + 1] = w

    return angles, velocities


def calculate_energy(angles, velocities, L, g):
    ke = 0.5 * mass * (L * velocities) ** 2
    pe = mass * g * L * (1 - np.cos(angles))

    total = ke + pe
    change = np.abs(total - total[0]) / max(total[0], 1e-12) * 100

    return ke, pe, total, change


def find_period(angles):
    crossings = np.flatnonzero(
        (angles[:-1] < 0) & (angles[1:] >= 0)
    )

    if len(crossings) < 2:
        return None

    crossing_times = time[crossings] - (
        angles[crossings] * dt /
        (angles[crossings + 1] - angles[crossings])
    )

    return crossing_times[1] - crossing_times[0]


def analyze_time_step(step):
    t = np.arange(0, total_time, step)

    a, w = integrate(
        length, gravity, current_initial_angle, t, step, 0.0
    )

    return float(np.max(
        calculate_energy(a, w, length, gravity)[3]
    ))


def run_simulation():
    global angle, angular_velocity, angular_acceleration
    global theoretical_angle, period, numerical_period
    global period_difference, kinetic_energy
    global potential_energy, total_energy, energy_error
    global maximum_energy_error, accuracy_errors

    angle, angular_velocity = integrate(
        length, gravity, current_initial_angle,
        time, dt, damping
    )

    angular_acceleration = (
        -(gravity / length) * np.sin(angle)
        - damping * angular_velocity
    )

    omega = math.sqrt(gravity / length)

    theoretical_angle = (
        math.radians(current_initial_angle)
        * np.cos(omega * time)
    )

    period = 2 * math.pi / omega
    numerical_period = find_period(angle)

    period_difference = (
        None if numerical_period is None
        else abs(numerical_period - period) / period * 100
    )

    (
        kinetic_energy,
        potential_energy,
        total_energy,
        energy_error
    ) = calculate_energy(
        angle, angular_velocity, length, gravity
    )

    maximum_energy_error = float(np.max(energy_error))

    accuracy_errors = [
        analyze_time_step(s) for s in steps
    ]


run_simulation()


# ==============================
# DASHBOARD
# ==============================

plt.style.use("dark_background")

fig = plt.figure(
    figsize=(11, 8),
    dpi=65,
    facecolor="#101827"
)

fig.suptitle(
    "PENDULUM SIMULATOR",
    fontsize=20,
    fontweight="bold",
    color="#38bdf8"
)

fig.subplots_adjust(
    left=0.10,
    right=0.95,
    top=0.89,
    bottom=0.32,
    hspace=0.85,
    wspace=0.35
)

gs = fig.add_gridspec(
    3, 2,
    height_ratios=[1.5, 0.7, 0.8]
)


def style_axis(ax, title):
    ax.set_facecolor("#172338")
    ax.set_title(title, color="#38bdf8")
    ax.grid(color="#334155", alpha=0.5)


# ==============================
# PENDULUM
# ==============================

ax_pendulum = fig.add_subplot(gs[0, 0])

style_axis(ax_pendulum, "PENDULUM MOTION")

ax_pendulum.set_xlim(-2.3, 2.3)
ax_pendulum.set_ylim(-2.3, 0.5)
ax_pendulum.set_aspect("equal")

ax_pendulum.plot(
    0, 0, "o",
    color="#facc15",
    markersize=9
)

rod, = ax_pendulum.plot(
    [], [],
    "o-",
    color="#38bdf8",
    linewidth=3,
    markersize=13,
    markerfacecolor="#facc15"
)


# ==============================
# LIVE PHYSICS DATA
# ==============================

ax_info = fig.add_subplot(gs[0, 1])
ax_info.axis("off")

ax_info.set_title(
    "LIVE PHYSICS DATA",
    color="#38bdf8"
)

info_text = ax_info.text(
    0.03, 0.98, "",
    fontsize=7.8,
    color="#e2e8f0",
    verticalalignment="top",
    linespacing=1.12,
    transform=ax_info.transAxes
)


# ==============================
# ANGULAR DISPLACEMENT
# ==============================

ax_graph = fig.add_subplot(gs[1, :])

style_axis(ax_graph, "ANGULAR DISPLACEMENT")

ax_graph.set_xlabel("Time (seconds)")
ax_graph.set_ylabel("Angle (degrees)")

numerical_line, = ax_graph.plot(
    time,
    np.degrees(angle),
    color="#38bdf8",
    linewidth=2,
    label="Damped motion"
)

theoretical_line, = ax_graph.plot(
    time,
    np.degrees(theoretical_angle),
    "--",
    color="#facc15",
    linewidth=1.5,
    label="Undamped, small-angle"
)

ax_graph.legend(
    facecolor="#172338",
    labelcolor="white",
    fontsize=8
)


# ==============================
# NUMERICAL ACCURACY
# ==============================

ax_accuracy = fig.add_subplot(gs[2, 0])

style_axis(ax_accuracy, "NUMERICAL ACCURACY")

ax_accuracy.set_xlabel("Time step (s)")
ax_accuracy.set_ylabel("Maximum energy error (%)")
ax_accuracy.set_xscale("log")

accuracy_line, = ax_accuracy.plot(
    steps,
    accuracy_errors,
    "o-",
    color="#facc15",
    linewidth=2,
    markersize=6
)


# ==============================
# PHASE SPACE
# ==============================

ax_phase = fig.add_subplot(gs[2, 1])

style_axis(ax_phase, "PHASE SPACE DIAGRAM")

ax_phase.set_xlabel("Angular displacement (degrees)")
ax_phase.set_ylabel("Angular velocity (rad/s)")

ax_phase.axhline(0, color="white", alpha=0.25)
ax_phase.axvline(0, color="white", alpha=0.25)

# Draw the complete trajectory ONCE.
# This avoids redrawing a growing line every animation frame.

phase_line, = ax_phase.plot(
    np.degrees(angle),
    angular_velocity,
    color="#38bdf8",
    linewidth=1.5
)

phase_point, = ax_phase.plot(
    [],
    [],
    "o",
    color="#facc15",
    markersize=7
)

ax_phase.set_xlim(-100, 100)
ax_phase.set_ylim(-12, 12)


# ==============================
# ENERGY WINDOW
# ==============================

energy_fig, ax_energy = plt.subplots(figsize=(8, 4))

energy_fig.canvas.manager.set_window_title(
    "Pendulum Energy"
)

energy_fig.suptitle(
    "MECHANICAL ENERGY",
    fontsize=13,
    fontweight="bold"
)

kinetic_line, = ax_energy.plot(
    time, kinetic_energy,
    label="K.E. - Kinetic Energy",
    linewidth=2
)

potential_line, = ax_energy.plot(
    time, potential_energy,
    label="P.E. - Potential Energy",
    linewidth=2
)

total_line, = ax_energy.plot(
    time, total_energy,
    "--",
    label="Total Mechanical Energy",
    linewidth=2
)

ax_energy.set_xlabel("Time (seconds)")
ax_energy.set_ylabel("Energy (J)")
ax_energy.grid(alpha=0.4)
ax_energy.legend(fontsize=9)

energy_fig.tight_layout()


# ==============================
# ANIMATION
# ==============================

def format_value(value, unit):
    return "N/A" if value is None else f"{value:.3f}{unit}"


def update(frame):

    a = angle[frame]

    x = length * np.sin(a)
    y = -length * np.cos(a)

    rod.set_data([0, x], [0, y])

    phase_point.set_data(
        [np.degrees(a)],
        [angular_velocity[frame]]
    )

    info_text.set_text(
        f"ANGLE: {np.degrees(a):.2f} degrees\n"
        f"ANGULAR VELOCITY: {angular_velocity[frame]:.3f} rad/s\n"
        f"ANGULAR ACCELERATION: {angular_acceleration[frame]:.3f} rad/s²\n"
        f"K.E. (KINETIC ENERGY): {kinetic_energy[frame]:.3f} J\n"
        f"P.E. (POTENTIAL ENERGY): {potential_energy[frame]:.3f} J\n"
        f"TOTAL ENERGY: {total_energy[frame]:.3f} J\n"
        f"ENERGY CHANGE: {energy_error[frame]:.2f}%\n"
        f"DAMPING COEFFICIENT: {damping:.2f} 1/s\n"
        f"SMALL-ANGLE PERIOD: {period:.3f} s\n"
        f"NUMERICAL PERIOD: {format_value(numerical_period, ' s')}\n"
        f"DIFF. FROM SMALL-ANGLE: {format_value(period_difference, '%')}"
    )

    return rod, info_text, phase_point


animation = FuncAnimation(
    fig,
    update,
    frames=range(0, len(time), 2),
    interval=40,
    blit=True,
    repeat=True,
    cache_frame_data=False
)


# ==============================
# SLIDERS
# ==============================

def make_slider(y, label, low, high, start):

    slider_ax = fig.add_axes(
        [0.18, y, 0.62, 0.022]
    )

    return Slider(
        slider_ax,
        label,
        low,
        high,
        valinit=start,
        color="#38bdf8"
    )


angle_slider = make_slider(
    0.22, "Initial angle", 5, 90, initial_angle
)

length_slider = make_slider(
    0.17, "Length (m)", 0.5, 2.0, length
)

gravity_slider = make_slider(
    0.12, "Gravity (m/s²)", 1.0, 25.0, gravity
)

damping_slider = make_slider(
    0.07, "Damping (1/s)", 0.0, 1.5, damping
)


def update_simulation():

    global length, gravity, current_initial_angle
    global damping

    length = length_slider.val
    gravity = gravity_slider.val
    current_initial_angle = angle_slider.val
    damping = damping_slider.val

    run_simulation()

    numerical_line.set_ydata(np.degrees(angle))
    theoretical_line.set_ydata(np.degrees(theoretical_angle))

    kinetic_line.set_ydata(kinetic_energy)
    potential_line.set_ydata(potential_energy)
    total_line.set_ydata(total_energy)

    accuracy_line.set_ydata(accuracy_errors)

    # Update phase-space trajectory only when sliders change.
    phase_line.set_data(
        np.degrees(angle),
        angular_velocity
    )

    max_angle = max(
        10,
        np.max(np.abs(np.degrees(angle))) * 1.15
    )

    max_velocity = max(
        1,
        np.max(np.abs(angular_velocity)) * 1.15
    )

    ax_phase.set_xlim(-max_angle, max_angle)
    ax_phase.set_ylim(-max_velocity, max_velocity)

    phase_point.set_data(
        [np.degrees(angle[0])],
        [angular_velocity[0]]
    )

    for axis in (ax_graph, ax_energy, ax_accuracy):
        axis.relim()
        axis.autoscale_view()

    animation.frame_seq = animation.new_frame_seq()

    fig.canvas.draw_idle()
    energy_fig.canvas.draw_idle()


# Delayed slider calculations

slider_timer = fig.canvas.new_timer(interval=250)
slider_timer.single_shot = True
slider_timer.add_callback(update_simulation)


def schedule_update(value):
    slider_timer.stop()
    slider_timer.start()


for slider in (
    angle_slider,
    length_slider,
    gravity_slider,
    damping_slider
):
    slider.on_changed(schedule_update)


# ==============================
# BUTTONS
# ==============================

def make_button(x, width, label):

    button_ax = fig.add_axes(
        [x, 0.015, width, 0.04]
    )

    return Button(
        button_ax,
        label,
        color="#172338",
        hovercolor="#334155"
    )


play_button = make_button(0.65, 0.08, "PLAY")
pause_button = make_button(0.74, 0.08, "PAUSE")
reset_button = make_button(0.84, 0.10, "RESET")


def play_animation(event):
    animation.event_source.start()


def pause_animation(event):
    animation.event_source.stop()


def reset_simulation(event):

    for slider in (
        angle_slider,
        length_slider,
        gravity_slider,
        damping_slider
    ):
        slider.reset()

    update_simulation()
    animation.event_source.start()


play_button.on_clicked(play_animation)
pause_button.on_clicked(pause_animation)
reset_button.on_clicked(reset_simulation)


# ==============================
# START
# ==============================

print("PENDULUM SIMULATOR")
print("------------------")
print("Optimized animation enabled.")
print("Phase-space trajectory is drawn only once.")

print("\nNUMERICAL ACCURACY")

for step, error in zip(steps, accuracy_errors):
    print(
        f"Time step: {step:.3f} s | "
        f"Maximum energy change: {error:.5f}%"
    )

plt.show()