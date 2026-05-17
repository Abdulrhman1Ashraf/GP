import serial
import time

arduino = serial.Serial('COM6', 9600)

time.sleep(2)

while True:

    arduino.write(b'HELLO\n')

    print("Sent: HELLO")

    time.sleep(1)