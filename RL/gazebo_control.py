
import subprocess
import os
import signal

def open_world(world_path, package='moving_bot', launch_file='diff_launch.py',
               gui=False, use_slam=False):
    # Default headless + no SLAM for faster RL training; pass gui=True for watching
    command = [
        'ros2',
        'launch',
        package,
        launch_file,
        f'world_name:={os.path.abspath(world_path)}',
        f'gui:={str(gui).lower()}',
        f'use_slam:={str(use_slam).lower()}',
    ]

    print("Starting Gazebo with command:")
    print(" ".join(command))

    proc = subprocess.Popen(
        command,
        preexec_fn=os.setsid,
        stdout=None,
        stderr=None
    )

    return proc


def close_world(proc, timeout=15):

    if proc is None or proc.poll() is not None:
        return

    try:
        # Send Ctrl+C equivalent to the entire process group
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)

        proc.wait(timeout=timeout)

    except subprocess.TimeoutExpired:
        print("Gazebo did not close normally. Sending SIGTERM...")

        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=5)

        except subprocess.TimeoutExpired:
            print("Force stopping remaining processes...")

            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait()

    except ProcessLookupError:
        pass

    print("Gazebo launch has stopped.")

