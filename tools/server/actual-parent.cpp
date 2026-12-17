#include "actual-parent.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <cerrno>
#    include <csignal>
#    include <unistd.h>
#endif

[[noreturn]] static void aci_parent_gone(int64_t parent_pid) {
    // stderr directly: the async common log may not flush before _Exit
    std::fprintf(stderr, "actual-server: parent process %lld exited; exiting with it\n", (long long) parent_pid);
    std::fflush(nullptr);
    // Nothing to drain: the manager was the only client. Exiting at once
    // releases the model's host and device memory.
    std::_Exit(0);
}

void aci_watch_parent(int64_t parent_pid) {
    if (parent_pid <= 0) {
        return;
    }
#if defined(_WIN32)
    HANDLE parent = OpenProcess(SYNCHRONIZE, FALSE, (DWORD) parent_pid);
    if (parent == nullptr) {
        aci_parent_gone(parent_pid);
    }
    std::thread([parent, parent_pid]() {
        WaitForSingleObject(parent, INFINITE);
        CloseHandle(parent);
        aci_parent_gone(parent_pid);
    }).detach();
#else
    // A direct parent is watched through getppid(), which changes once the
    // parent exits (the engine is reparented) and is immune to pid reuse.
    // Otherwise (a wrapper between them) the pid is probed with kill(pid, 0).
    // Unlike PR_SET_PDEATHSIG this does not fire when only the thread that
    // spawned the engine exits, and it works on macOS too.
    const bool direct_parent = (int64_t) getppid() == parent_pid;
    auto alive = [parent_pid, direct_parent]() {
        if (direct_parent) {
            return (int64_t) getppid() == parent_pid;
        }
        return kill((pid_t) parent_pid, 0) == 0 || errno == EPERM;
    };
    if (!alive()) {
        aci_parent_gone(parent_pid);
    }
    std::thread([alive, parent_pid]() {
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            if (!alive()) {
                aci_parent_gone(parent_pid);
            }
        }
    }).detach();
#endif
}
