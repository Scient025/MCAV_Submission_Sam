#pragma once

#include <vector>
#include <string>
#include <sstream>
#include <algorithm>

#include "mcav_hardware_interface/system_interface.hpp"
#include "mcav_hardware_interface/handle.hpp"
#include "mcav_hardware_interface/types/hardware_interface_type_values.hpp"
#include "rclcpp/macros.hpp"
#include "rclcpp/logger.hpp"
#include "pluginlib/class_list_macros.hpp"

#include "uart_interface.hpp"

namespace MCAV_hardware {

class MCAVSystem : public mcav_hardware_interface::SystemInterface {

public:
	mcav_hardware_interface::CallbackReturn on_init(
		const mcav_hardware_interface::HardwareInfo & info) override {

		if (SystemInterface::on_init(info) != mcav_hardware_interface::CallbackReturn::SUCCESS) {
			return mcav_hardware_interface::CallbackReturn::ERROR;
		}

		size_t num_joints = info.joints.size();
		hw_positions_.assign(num_joints, 0.0);
		hw_velocities_.assign(num_joints, 0.0);
		hw_commands_.assign(num_joints, 0.0);

		// Just parse config here. Actual hardware connection (UART) is
		// deferred to on_configure, per the ros2_control lifecycle
		// convention: on_init should never touch physical I/O.
		uart_port_ = info.hardware_parameters.count("uart_port")
			? info.hardware_parameters.at("uart_port") : "/dev/ttyUSB0";
		baud_rate_ = info.hardware_parameters.count("baud_rate")
			? std::stoi(info.hardware_parameters.at("baud_rate")) : 115200;

		return mcav_hardware_interface::CallbackReturn::SUCCESS;
	}

	mcav_hardware_interface::CallbackReturn on_configure(
		const rclcpp_lifecycle::State & /*previous_state*/) override {

		// Open the UART link to the motor/encoder board here, not in
		// on_init. This lets the controller_manager retry configuration
		// (e.g. board plugged in late) without reloading the whole plugin.
		if (!uart_.open(uart_port_, baud_rate_)) {
			RCLCPP_ERROR(rclcpp::get_logger("MCAVSystem"),
				"Failed to open UART port %s", uart_port_.c_str());
			return mcav_hardware_interface::CallbackReturn::ERROR;
		}

		return mcav_hardware_interface::CallbackReturn::SUCCESS;
	}

	mcav_hardware_interface::CallbackReturn on_cleanup(
		const rclcpp_lifecycle::State & /*previous_state*/) override {

		uart_.close();
		return mcav_hardware_interface::CallbackReturn::SUCCESS;
	}

	mcav_hardware_interface::CallbackReturn on_activate(
		const rclcpp_lifecycle::State & /*previous_state*/) override {

		// Do one read of the real hardware state before control starts.
		// Without this, a controller assumes commands start from 0 and
		// the joint's first command can be a large, sudden jump from
		// wherever the hardware actually is.
		std::string line;
		if (uart_.readLine(line)) {
			std::stringstream ss(line);
			std::string joint_field;
			size_t i = 0;
			while (std::getline(ss, joint_field, ';') && i < hw_positions_.size()) {
				std::stringstream js(joint_field);
				std::string pos_str, vel_str;
				if (std::getline(js, pos_str, ',') && std::getline(js, vel_str, ',')) {
					hw_positions_[i] = std::stod(pos_str);
					hw_velocities_[i] = std::stod(vel_str);
				}
				++i;
			}
		} else {
			RCLCPP_WARN(rclcpp::get_logger("MCAVSystem"),
				"No initial hardware state available on activation, defaulting to zero");
		}

		std::fill(hw_commands_.begin(), hw_commands_.end(), 0.0);
		return mcav_hardware_interface::CallbackReturn::SUCCESS;
	}

	mcav_hardware_interface::CallbackReturn on_deactivate(
		const rclcpp_lifecycle::State & /*previous_state*/) override {

		// Stop the vehicle before giving up control authority.
		std::fill(hw_commands_.begin(), hw_commands_.end(), 0.0);
		write(rclcpp::Time(0), rclcpp::Duration(0, 0));
		return mcav_hardware_interface::CallbackReturn::SUCCESS;
	}

	std::vector<mcav_hardware_interface::StateInterface> export_state_interfaces() override {
		std::vector<mcav_hardware_interface::StateInterface> state_interfaces;
		for (size_t i = 0; i < info_.joints.size(); ++i) {
			const auto & joint = info_.joints[i];
			state_interfaces.emplace_back(joint.name, mcav_hardware_interface::HW_IF_POSITION, &hw_positions_[i]);
			state_interfaces.emplace_back(joint.name, mcav_hardware_interface::HW_IF_VELOCITY, &hw_velocities_[i]);
		}
		return state_interfaces;
	}

	std::vector<mcav_hardware_interface::CommandInterface> export_command_interfaces() override {
		std::vector<mcav_hardware_interface::CommandInterface> command_interfaces;
		for (size_t i = 0; i < info_.joints.size(); ++i) {
			const auto & joint = info_.joints[i];
			command_interfaces.emplace_back(joint.name, mcav_hardware_interface::HW_IF_VELOCITY, &hw_commands_[i]);
		}
		return command_interfaces;
	}

	mcav_hardware_interface::return_type read(
		const rclcpp::Time & /*time*/, const rclcpp::Duration & /*period*/) override {

		// Expected line format from the microcontroller:
		// "<pos_0>,<vel_0>;<pos_1>,<vel_1>;...\n"
		std::string line;
		if (!uart_.readLine(line)) {
			RCLCPP_WARN(rclcpp::get_logger("MCAVSystem"), "UART read timeout/failure");
			return mcav_hardware_interface::return_type::ERROR;
		}

		std::stringstream ss(line);
		std::string joint_field;
		size_t i = 0;

		while (std::getline(ss, joint_field, ';') && i < hw_positions_.size()) {
			std::stringstream js(joint_field);
			std::string pos_str, vel_str;
			if (std::getline(js, pos_str, ',') && std::getline(js, vel_str, ',')) {
				hw_positions_[i] = std::stod(pos_str);
				hw_velocities_[i] = std::stod(vel_str);
			}
			++i;
		}

		return mcav_hardware_interface::return_type::OK;
	}

	mcav_hardware_interface::return_type write(
		const rclcpp::Time & /*time*/, const rclcpp::Duration & /*period*/) override {

		// Serialize velocity commands into a single UART frame:
		// "<cmd_0>,<cmd_1>,...,<cmd_n>\n"
		std::stringstream ss;
		for (size_t i = 0; i < hw_commands_.size(); ++i) {
			ss << hw_commands_[i];
			if (i + 1 < hw_commands_.size()) ss << ",";
		}
		ss << "\n";

		if (!uart_.write(ss.str())) {
			RCLCPP_WARN(rclcpp::get_logger("MCAVSystem"), "UART write failed");
			return mcav_hardware_interface::return_type::ERROR;
		}

		return mcav_hardware_interface::return_type::OK;
	}

	mcav_hardware_interface::CallbackReturn on_error(const rclcpp_lifecycle::State &) override {
		RCLCPP_ERROR(rclcpp::get_logger("MCAVSystem"), "Hardware error detected, attempting reset");

		// Zero out commands immediately so a stale velocity isn't reapplied
		// if the hardware comes back online mid-cycle.
		std::fill(hw_commands_.begin(), hw_commands_.end(), 0.0);

		if (!uart_.reset()) {
			RCLCPP_ERROR(rclcpp::get_logger("MCAVSystem"), "UART reset failed, staying in error state");
			return mcav_hardware_interface::CallbackReturn::ERROR;
		}

		return mcav_hardware_interface::CallbackReturn::SUCCESS;
	}

private:
	std::vector<double> hw_positions_;
	std::vector<double> hw_velocities_;
	std::vector<double> hw_commands_;
	UartInterface uart_;
	std::string uart_port_;
	int baud_rate_ = 115200;
};

}  // namespace MCAV_hardware

// Required for ros2_control's controller_manager to discover and load this
// class dynamically at runtime. Without this, the plugin is invisible to
// the framework regardless of how correct the class itself is.
PLUGINLIB_EXPORT_CLASS(MCAV_hardware::MCAVSystem, mcav_hardware_interface::SystemInterface)