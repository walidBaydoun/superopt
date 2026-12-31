// The same QFT on 4 qubits without two-qubit gates. Each qubit is measured as soon as it is done, and the results steer the ones after it.
// The bits of the result come out in reverse order.
OPENQASM 3.0;
include "stdgates.inc";
qubit[4] q;
bit[4] c;

x q[0]; x q[2];
h q[3];
c[3] = measure q[3];
if (c[3]) { p(pi/2) q[2]; }
h q[2];
c[2] = measure q[2];
if (c[2]) { p(pi/2) q[1]; }
if (c[3]) { p(pi/4) q[1]; }
h q[1];
c[1] = measure q[1];
if (c[1]) { p(pi/2) q[0]; }
if (c[2]) { p(pi/4) q[0]; }
if (c[3]) { p(pi/8) q[0]; }
h q[0];
c[0] = measure q[0];
