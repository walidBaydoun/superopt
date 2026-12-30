// Moves the state of qubit 0 to qubit 2, with two measurements and two corrections.
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[3] c;

ry(1.1) q[0];                    // the state to send
h q[1];                          // an entangled pair
cx q[1], q[2];
cx q[0], q[1];
h q[0];
c[0] = measure q[0];
c[1] = measure q[1];
if (c[1]) { x q[2]; }
if (c[0]) { z q[2]; }
c[2] = measure q[2];
