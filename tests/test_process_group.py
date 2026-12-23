import subprocess
import sys

import stand_in_runtime
from arty_engine.processgroup import ProcessGroup
from stand_in_runtime import is_gone


def test_what_a_program_leaves_running_ends_when_it_ends_itself():
    leaves_a_child = "import subprocess, sys; print(subprocess.Popen([sys.executable, sys.argv[1], 'child'], text=True, " \
                     "stdout=subprocess.PIPE).stdout.readline())"
    process = ProcessGroup([sys.executable, "-c", leaves_a_child, stand_in_runtime.__file__], stdout=subprocess.PIPE,
                           text=True, start_new_session=True)
    port = int(process.stdout.readline())
    process.stdout.close()
    assert process.wait(30) == 0 and is_gone(port)
