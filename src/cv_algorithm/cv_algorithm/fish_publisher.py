import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import csv
import os
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy

# Path to CSV and flag file
CSV_PATH = '/home/khadas/computer-vision/yolo_output/send_data.csv'
FLAG_PATH = '/home/khadas/computer-vision/yolo_output/publishing.flag'


def create_compatible_qos():
    profile = QoSProfile(
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=10,
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        # Python QoSProfile doesn't expose deadline/lifespan/liveliness directly
    )
    return profile


class FishPublisher(Node):
    def __init__(self):
        super().__init__('fish_publisher')
        qos = create_compatible_qos()
        self.publisher_ = self.create_publisher(Float32MultiArray, 'fish_data', qos)
        self.timer = self.create_timer(1.0, self.timer_callback)  # check every 1 second

    def timer_callback(self):
        if not os.path.exists(FLAG_PATH):
            return  # No trigger, skip

        if not os.path.exists(CSV_PATH):
            self.get_logger().info(f"CSV file does not exist: {CSV_PATH}")
            return

        with open(CSV_PATH, 'r') as csvfile:
            reader = csv.reader(csvfile)
            for row in reader:
                if not row:
                    continue
                msg = Float32MultiArray()
                try:
                    msg.data = [float(val.strip()) for val in row if val.strip()]
                    self.publisher_.publish(msg)
                    self.get_logger().info(f'Published: {msg.data}')
                except ValueError:
                    self.get_logger().warn(f"Skipping invalid row: {row}")

        # Clear the CSV
        open(CSV_PATH, 'w').close()
        self.get_logger().info("CSV cleared.")

        # Remove flag to signal done
        os.remove(FLAG_PATH)

def main(args=None):
    rclpy.init(args=args)
    node = FishPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
