import serial

VALID_COMMANDS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP"}

class RobotController:
    def __init__(self, port: str, baudrate: int = 9600):
        self.serial = serial.Serial(port, baudrate, timeout=1)

    def send(self, command: str):
        if command not in VALID_COMMANDS:
            raise ValueError(f"Invalid command: {command}")
        self.serial.write(f"{command}\n".encode("ascii"))

    def close(self):
        if self.serial.is_open:
            self.send("STOP")
            self.serial.close()
