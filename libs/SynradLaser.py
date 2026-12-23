# добавить остальные функции
import serial
import winsound
import time
import functools
import threading
from collections import namedtuple

frequency = 750  # Set Frequency To 2500 Hertz
duration = 100  # Set Duration To 1000 ms == 1 second


# state reported by UC-2000: setpoint and measured power are in % of the rated power;
# power is None when it is not valid (open loop modes)
LaserStatus = namedtuple('LaserStatus', 'mode is_on setpoint power')

OPEN_LOOP_MODES = (0, 1, 2)  # MANUAL, ANC, ANV: the Power byte is meaningless


def parseStatus(answer):
    '''Decode the answer to the Status Request (UC-2000 manual, p. 3-19):
    ACK, status 1, status 2, PWM (SET), Power, checksum.'''
    if len(answer) != 6 or answer[0] != 0xAA:
        raise ValueError("Inappropriate status answer: " + str(answer))
    if (255 - sum(answer[1:5]) % 256) != answer[5]:
        raise ValueError("Wrong status checksum: " + str(answer))
    mode = answer[1] & 0b111
    power = None if mode in OPEN_LOOP_MODES else answer[4] / 2
    return LaserStatus(mode, bool(answer[1] & 0b10000), answer[3] / 2, power)


def exclusive(method):
    '''One command at a time: the power is polled from a separate thread.'''
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self.ioLock:
            return method(self, *args, **kwargs)
    return wrapper


class Laser(serial.Serial):
    def __init__(self,COMPort):
        self.ioLock = threading.RLock()
        super().__init__(port=COMPort,
             baudrate=9600,
             parity=serial.PARITY_NONE,
             stopbits=serial.STOPBITS_ONE,
             bytesize=serial.EIGHTBITS,
             timeout = 0.4)
        self.pause=0.01
        self.repeat=0.1
        self. maxAttempts = 10;
        self.setMode('MANCLOSED')

    def writeP(self, byte):
        time.sleep(self.pause)
        self.write(byte)

    def readP(self):
        time.sleep(self.pause)
        return self.read(1)

    def checkACK(self):
        time.sleep(self.pause)
        ack = self.read(1)
        if ack == b'\xAA':
            return True
        elif ack == b'\x3F':
            return False
        else:
            raise ValueError("ValueError: Inappropriate acknowledge value: " + str(ack))

    @exclusive
    def close(self):
        super().close()

    @exclusive
    def readStatus(self):
        '''Current state of the laser as LaserStatus. Raises if there is no valid answer.'''
        self.reset_input_buffer()
        self.write(b'\x7E')
        try:
            return parseStatus(self.read(6))
        except ValueError:
            # a late answer must not be taken for the ACK of the next command
            time.sleep(0.05)
            self.reset_input_buffer()
            raise

    @exclusive
    def getStatus(self):
        stat = []
        self.writeP(b'\x7E')
        self.checkACK()
        for i in range(0,5):
            stat.append(self.readP())
#        print (stat)
        return stat


    @exclusive
    def setOn(self):
        winsound.Beep(frequency, duration)
        attempt = 0
        print('Turning on laser')
        while True:
            attempt+=1
            self.writeP(b'\x5B')
            self.writeP(b'\x75')
            self.writeP(b'\x8A')
            time.sleep(self.repeat)
            if self.checkACK():
                print('Laser is on (',attempt,')')
                break
            if attempt == self.maxAttempts:
                print('WARNING!!! Could not set the laser on; PLEASE TURN OFF THE LASER MANUALLY')
                break
            time.sleep(self.repeat)

    @exclusive
    def setOff(self):
        winsound.Beep(frequency*2, duration)
        attempt = 0
        print('Turning off laser')
        while True:
            attempt+=1
            self.writeP(b'\x5B')
            self.writeP(b'\x76')
            self.writeP(b'\x89')
            if self.checkACK():
                print('Laser is off (', attempt, ')')
                break
            if attempt == self.maxAttempts:
                print('WARNING!!! COULD NOT TURN THE LASER OFF; PLEASE TURN OFF MANUALLY')
                break
            time.sleep(self.repeat)


    def setOnForShort(self,PulseDuration):
        self.SetOn()
        time.sleep(PulseDuration)
        self.SetOff()
        print('Laser pulse was applied')

    @exclusive
    def setMode(self,ModeKey):
        ModeKeys={
                'Manual':0x70,
                'ANC':0x71,
                'ANV':0x72,
                'MANCLOSED':0x73,
                'ANVCLOSED':0x74}

        Command=ModeKeys[ModeKey]
        CheckSumCommand=(255-int(Command))
        attempt = 0
        print('Changing mode of laser')
        while True:
            attempt+=1
            self.writeP(b'\x5B')
            self.writeP(Command.to_bytes(1,byteorder='big'))
            self.writeP(CheckSumCommand.to_bytes(1,byteorder='big'))
            if self.checkACK():
                print('Laser operation mode changed ( ', attempt, ')')
                break
            if attempt == self.maxAttempts:
                print('WARNING!!! COULD NOT CHANGE THE STATE; PLEASE TURN OFF THE LASER MANUALLY')
                break
            time.sleep(self.repeat)

    @exclusive
    def setPower(self,Power):


        Command = int(Power*2)
        attempt = 0
        print('Setting power of laser')
        while True:
            attempt+=1
            CheckSumCommand=(255-(0x7F + Command) & (2**8 - 1))
            self.writeP(b'\x5B')
            self.writeP(b'\x7F')
            self.writeP(Command.to_bytes(1,byteorder='big'))
            self.writeP(CheckSumCommand.to_bytes(1,byteorder='big'))
            if self.checkACK():
                print('Laser power is set to ',Power, '% (', attempt, ')')
                break
            if attempt == self.maxAttempts:
                print('WARNING!!! COULD NOT CHANGE THE POWER; PLEASE TURN OFF THE LASER MANUALLY')
                break
            time.sleep(self.repeat)