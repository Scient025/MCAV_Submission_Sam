#pragma once

#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <iostream>
#include <termios.h>
#include <unistd.h>



using namespace std;

// Simple struct holding wheel feedback from the MCU over UART
struct WheelFeedback
{
    double left_pos  = 0.0;  // [rad]
    double right_pos = 0.0;  // [rad]
    double left_vel  = 0.0;  // [rad/s]
    double right_vel = 0.0;  // [rad/s]
};

class UartInterface
{
public:
    UartInterface() = default;
        bool open(const std::string & port_name, int baud_rate = B115200) {
            port_name_ = port_name;
            baud_rate_ = baud_rate;

            // Use your POSIX helper functions
            fd_ = openSerialPort(port_name.c_str());
            if (fd_ < 0) {
                std::cerr << "[UART] Failed to open " << port_name << "\n";
                return false;
            }

            if (!configureSerialPort(fd_, baud_rate_)) {
                std::cerr << "[UART] Failed to configure serial port\n";
                closeSerialPort(fd_);
                fd_ = -1;
                return false;
            }

            is_open_ = true;
            return true;
        }

        void close() {
            if (is_open_ && fd_ >= 0) {
                closeSerialPort(fd_);
                fd_ = -1;
                is_open_ = false;
            }
        }

        bool isOpen() const { return is_open_; }

        bool writeMessage(const std::string & msg) {
            if (!is_open_) return false;
            int written = writeToSerialPort(fd_, msg.c_str(), msg.size());
            return (written == (int)msg.size());
        }

        bool readMessage(std::string & out) {
            if (!is_open_) return false;

            char buffer[128];
            int n = readFromSerialPort(fd_, buffer, sizeof(buffer));
            if (n <= 0)
                return false;

            out.assign(buffer, n);
            return true;
        }

        void sendVelocityCommands(double left, double right){
            if (!is_open_) return;

            char packet[16];
            memcpy(&packet[0],  &left,  sizeof(double));
            memcpy(&packet[8],  &right, sizeof(double));

            writeToSerialPort(fd_, packet, sizeof(packet));
        }

        bool reset() {
            if (port_name_.empty()) {
                return false;
            }
            close();
            return open(port_name_, baud_rate_);
        }

    private:
        bool is_open_ = false;
        int  fd_ = -1;
        std::string port_name_;
        int baud_rate_ = B115200;
        WheelFeedback fb;

};