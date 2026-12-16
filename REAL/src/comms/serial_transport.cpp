#include "comms/serial_transport.hpp"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <poll.h>
#include <termios.h>
#include <unistd.h>
#include <utility>

namespace real_comms {
namespace {

bool baud_to_speed(int baudrate, speed_t& speed) {
  switch (baudrate) {
    case 9600:
      speed = B9600;
      return true;
    case 19200:
      speed = B19200;
      return true;
    case 38400:
      speed = B38400;
      return true;
    case 57600:
      speed = B57600;
      return true;
    case 115200:
      speed = B115200;
      return true;
    case 230400:
      speed = B230400;
      return true;
#ifdef B460800
    case 460800:
      speed = B460800;
      return true;
#endif
#ifdef B500000
    case 500000:
      speed = B500000;
      return true;
#endif
#ifdef B921600
    case 921600:
      speed = B921600;
      return true;
#endif
#ifdef B1000000
    case 1000000:
      speed = B1000000;
      return true;
#endif
    default:
      return false;
  }
}

}  // namespace

SerialTransport::SerialTransport(const real_aim::CalibConfig& config)
    : SerialTransport(config.runtime.comms.device, config.runtime.comms.baudrate) {}

SerialTransport::SerialTransport(std::string device, int baudrate)
    : device_(std::move(device)), baudrate_(baudrate) {}

SerialTransport::~SerialTransport() {
  close();
}

bool SerialTransport::open() {
  if (fd_ >= 0) return true;

  speed_t speed = B0;
  if (!baud_to_speed(baudrate_, speed)) {
    return false;
  }

  const int fd = ::open(device_.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
  if (fd < 0) {
    return false;
  }

  termios tio{};
  if (::tcgetattr(fd, &tio) != 0) {
    ::close(fd);
    return false;
  }
  ::cfmakeraw(&tio);
  tio.c_cflag &= ~(static_cast<tcflag_t>(PARENB) | static_cast<tcflag_t>(CSTOPB) |
                   static_cast<tcflag_t>(CSIZE));
  tio.c_cflag |= static_cast<tcflag_t>(CS8 | CLOCAL | CREAD);
#ifdef CRTSCTS
  tio.c_cflag &= ~static_cast<tcflag_t>(CRTSCTS);
#endif
  tio.c_iflag &= ~(static_cast<tcflag_t>(IXON) | static_cast<tcflag_t>(IXOFF) |
                   static_cast<tcflag_t>(IXANY));
  tio.c_oflag = 0;
  tio.c_lflag = 0;
  tio.c_cc[VMIN] = 0;
  tio.c_cc[VTIME] = 0;
  if (::cfsetispeed(&tio, speed) != 0 || ::cfsetospeed(&tio, speed) != 0) {
    ::close(fd);
    return false;
  }
  if (::tcsetattr(fd, TCSANOW, &tio) != 0) {
    ::close(fd);
    return false;
  }
  (void)::tcflush(fd, TCIOFLUSH);
  fd_ = fd;
  return true;
}

void SerialTransport::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

bool SerialTransport::is_open() const {
  return fd_ >= 0;
}

int SerialTransport::read_some(uint8_t* buffer, std::size_t max_len, int timeout_ms) {
  if (fd_ < 0 || buffer == nullptr || max_len == 0) {
    return -1;
  }
  pollfd pfd{};
  pfd.fd = fd_;
  pfd.events = POLLIN;
  int poll_rc = 0;
  do {
    poll_rc = ::poll(&pfd, 1, timeout_ms);
  } while (poll_rc < 0 && errno == EINTR);
  if (poll_rc < 0) {
    return -1;
  }
  if (poll_rc == 0) {
    return 0;
  }
  if ((pfd.revents & (POLLIN | POLLPRI)) != 0) {
    ssize_t n = 0;
    do {
      n = ::read(fd_, buffer, max_len);
    } while (n < 0 && errno == EINTR);
    if (n > 0) {
      return static_cast<int>(n);
    }
    if (n == 0) {
      return -1;  // peer closed / hangup
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      return 0;
    }
    return -1;
  }
  if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
    return -1;
  }
  return 0;
}

bool SerialTransport::write_all(const uint8_t* data, std::size_t len) {
  if (fd_ < 0 || (data == nullptr && len > 0)) {
    return false;
  }
  std::size_t sent = 0;
  while (sent < len) {
    const ssize_t n = ::write(fd_, data + sent, len - sent);
    if (n > 0) {
      sent += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      pollfd pfd{};
      pfd.fd = fd_;
      pfd.events = POLLOUT;
      const int rc = ::poll(&pfd, 1, 5);
      if (rc > 0 && (pfd.revents & POLLOUT) != 0) {
        continue;
      }
      return false;
    }
    return false;
  }
  return true;
}

}  // namespace real_comms
