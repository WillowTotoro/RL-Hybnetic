"""Ideal simulated coil with the same current feedback interface as hardware."""

import math


class IdealCoil:
    """Instantaneous current response, held until the next finite command."""

    def __init__(self):
        self.current_a = 0.0

    def command(self, current_a):
        if not math.isfinite(current_a):
            return False
        self.current_a = float(current_a)
        return True


def main(args=None):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from hybnetic_interfaces.msg import MagneticInputs
    from std_msgs.msg import Float64

    rclpy.init(args=args)
    node = rclpy.create_node('sim_coil')
    coil = IdealCoil()
    publisher = node.create_publisher(Float64, '/hybnetic/actual_coil_current', 10)

    def command(msg):
        if not coil.command(msg.coil_current):
            node.get_logger().warning('Ignoring nonfinite coil current command',
                                      throttle_duration_sec=2.0)

    def publish():
        publisher.publish(Float64(data=coil.current_a))

    node.create_subscription(MagneticInputs, '/hybnetic/magnetic_inputs', command, 10)
    node.create_timer(0.05, publish)
    node.get_logger().info('Ideal simulated coil: 20 Hz feedback, initial current 0 A')
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
