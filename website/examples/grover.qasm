// Grover's search over 8 entries: two rounds find the marked one, 111, with 95% probability.
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[3] c;

h q;
// round 1: mark 111, then reflect about the mean
h q[2]; ccx q[0], q[1], q[2]; h q[2];
h q; x q;
h q[2]; ccx q[0], q[1], q[2]; h q[2];
x q; h q;
// round 2
h q[2]; ccx q[0], q[1], q[2]; h q[2];
h q; x q;
h q[2]; ccx q[0], q[1], q[2]; h q[2];
x q; h q;
c = measure q;
