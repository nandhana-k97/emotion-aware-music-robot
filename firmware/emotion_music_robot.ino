// Arduino/ESP32-compatible line-command motor controller starter.
// Update the motor pins for your L298N/TB6612FNG wiring before powering motors.
const int ENA = 5, IN1 = 6, IN2 = 7;
const int ENB = 9, IN3 = 10, IN4 = 11;
const int SPEED = 170; // 0..255; begin slowly while wheels are off the ground.

void motor(int enablePin, int a, int b, int direction) {
  analogWrite(enablePin, direction == 0 ? 0 : SPEED);
  digitalWrite(a, direction > 0 ? HIGH : LOW);
  digitalWrite(b, direction < 0 ? HIGH : LOW);
}
void stopRobot() { motor(ENA, IN1, IN2, 0); motor(ENB, IN3, IN4, 0); }
void forward()   { motor(ENA, IN1, IN2, 1); motor(ENB, IN3, IN4, 1); }
void backward()  { motor(ENA, IN1, IN2,-1); motor(ENB, IN3, IN4,-1); }
void left()      { motor(ENA, IN1, IN2,-1); motor(ENB, IN3, IN4, 1); }
void right()     { motor(ENA, IN1, IN2, 1); motor(ENB, IN3, IN4,-1); }

void setup() {
  Serial.begin(9600);
  pinMode(ENA, OUTPUT); pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT);
  pinMode(ENB, OUTPUT); pinMode(IN3, OUTPUT); pinMode(IN4, OUTPUT);
  stopRobot();
}
void loop() {
  if (!Serial.available()) return;
  String command = Serial.readStringUntil('\n');
  command.trim();
  if (command == "FORWARD") forward();
  else if (command == "BACKWARD") backward();
  else if (command == "LEFT") left();
  else if (command == "RIGHT") right();
  else stopRobot(); // Unknown or STOP commands fail safely.
}
