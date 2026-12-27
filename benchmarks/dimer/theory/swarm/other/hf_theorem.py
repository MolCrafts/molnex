"""Hellmann-Feynman electrostatic forces from RHF densities vs analytic gradients.
Also: how compact an atom-centred density representation preserves them."""
import numpy as np, sys
from pyscf import gto, scf, df
np.set_printoptions(precision=5, suppress=True, linewidth=150)

def hf_force(mol, dm):
    """-dE/dR_A assuming density does not follow nuclei: pure electrostatics."""
    F = np.zeros((mol.natm, 3))
    Z = mol.atom_charges(); R = mol.atom_coords()
    for A in range(mol.natm):
        with mol.with_rinv_origin(R[A]):
            M = mol.intor('int1e_iprinv', comp=3)      # <nabla mu|1/r_A|nu>
        dV = M + M.transpose(0, 2, 1)                  # d<mu|1/r_A|nu>/dR_A
        g = -Z[A] * np.einsum('xij,ij->x', dV, dm)     # d/dR_A of Tr[D v_A]
        for B in range(mol.natm):
            if B != A:
                d = R[A] - R[B]
                g += -Z[A] * Z[B] * d / np.linalg.norm(d) ** 3
        F[A] = -g
    return F

geoms = {
 'H2O': 'O 0 0 0.1173; H 0 0.80 -0.4692; H 0 -0.7572 -0.4692',   # one OH stretched
 'NH3': 'N 0 0 0.15; H 0 0.9377 -0.2; H 0.8121 -0.4689 -0.2726; H -0.8121 -0.4689 -0.2726',
 'CH4': 'C 0 0 0.05; H 0.6291 0.6291 0.6291; H -0.6291 -0.6291 0.6291; H -0.6291 0.6291 -0.6291; H 0.6291 -0.6291 -0.6291',
}
def unc(b):
    return b
def main():
    for name, atom in geoms.items():
        print('====', name)
        for basis, uncontract in [('6-31g*', False), ('6-31g*', True), ('cc-pvtz', False), ('cc-pvqz', True), ('cc-pcvqz', True)]:
            if basis == 'aug-cc-pcv5z' and name != 'H2O': continue
            b = ('unc-' + basis) if uncontract else basis
            if 'pcv' in basis:
                heavy = 'O' if name == 'H2O' else name[0]
                bb = {heavy: b, 'H': b.replace('pcv', 'pv')}
            else:
                bb = b
            mol = gto.M(atom=atom, basis=bb, verbose=0)
            mf = scf.RHF(mol).run(conv_tol=1e-11)
            Fa = -mf.nuc_grad_method().kernel()
            Fh = hf_force(mol, mf.make_rdm1())
            err = Fh - Fa
            print(f'{b:18s} nao={mol.nao:4d} E={mf.e_tot:.6f} |F_an|max={np.abs(Fa).max():.4f}  HF-err per atom (norm, Ha/bohr):',
                  np.linalg.norm(err, axis=1), ' sum F_HF:', Fh.sum(0))

if __name__ == '__main__':
    main()
