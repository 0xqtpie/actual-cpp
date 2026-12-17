#pragma once

#include <cstdint>

// Actual fork: tie the engine's lifetime to its manager (--parent-pid). When
// parent_pid exits, actual-server logs and exits at once, so a crashed or
// SIGKILLed manager never leaves an engine holding model memory.
// No-op for parent_pid <= 0.
void aci_watch_parent(int64_t parent_pid);
