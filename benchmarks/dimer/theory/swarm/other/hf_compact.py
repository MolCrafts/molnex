"""How compact an atom-centred density preserves Hellmann-Feynman forces.
Reference density: RHF / unc-cc-pCVQZ (HF theorem nearly satisfied). Fit it (Coulomb metric)
to atom-centred auxiliary sets truncated at l_max, compute purely electrostatic forces."""
import numpy as np
from pyscf import gto, scf, df
from hf_theorem import hf_force, geoms
np.set_printoptions(precision=4, suppress=True, linewidth=160)

def steep_mol(mol, a=1e7):
    atoms = [(f'GHOST-{mol.atom_symbol(i)}', mol.atom_coord(i)) for i in range(mol.natm)]
    m = gto.M(atom=atoms, unit='Bohr', basis={f'GHOST-{s}': [[0, [a, 1.0]]] for s in set(mol.atom_symbol(i) for i in range(mol.natm))}, verbose=0)
    return m, (2 * np.pi / a) ** 0.75

def es_force_from_aux(mol, auxmol, d):
    sm, q = steep_mol(mol)
    big = sm + auxmol
    ns = sm.nbas
    ip = big.intor('int2c2e_ip1', comp=3, shls_slice=(0, ns, ns, big.nbas)) / q   # (nabla delta_A | P)
    Z = mol.atom_charges(); R = mol.atom_coords()
    F = np.zeros((mol.natm, 3))
    for A in range(mol.natm):
        F[A] = -Z[A] * ip[:, A, :] @ d
        for B in range(mol.natm):
            if B != A:
                dd = R[A] - R[B]; F[A] += Z[A] * Z[B] * dd / np.linalg.norm(dd) ** 3
    return F

def trunc_aux(mol, auxname, lmax, unc=True):
    bas = {}
    for s in set(mol.atom_symbol(i) for i in range(mol.natm)):
        b = gto.basis.load(auxname, s)
        if unc: b = gto.uncontract(b)
        bas[s] = [x for x in b if x[0] <= lmax]
    return df.addons.make_auxmol(mol, bas)

for name in ['H2O', 'NH3', 'CH4']:
    heavy = 'O' if name == 'H2O' else name[0]
    mol = gto.M(atom=geoms[name], basis={heavy: 'unc-cc-pcvqz', 'H': 'unc-cc-pvqz'}, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    dm = mf.make_rdm1()
    Fa = -mf.nuc_grad_method().kernel(); Fh = hf_force(mol, dm)
    print('====', name, 'E', mf.e_tot, ' analytic |F| per atom', np.linalg.norm(Fa, axis=1))
    print('  exact-density HF error per atom   ', np.linalg.norm(Fh - Fa, axis=1))
    for auxname in ['cc-pvqz-jkfit', 'def2-universal-jfit']:
        for lmax in [0, 1, 2, 3, 4]:
            aux = trunc_aux(mol, auxname, lmax)
            j2c = aux.intor('int2c2e'); j3c = df.incore.aux_e2(mol, aux, 'int3c2e')
            rhs = np.einsum('ijP,ij->P', j3c, dm)
            d = np.linalg.solve(j2c, rhs)
            # fitted-density Coulomb self-energy error
            eJ = 0.5 * np.einsum('ij,ij->', mf.get_j(dm=dm), dm); eJfit = 0.5 * rhs @ d
            F = es_force_from_aux(mol, aux, d)
            print(f'  {auxname:20s} lmax={lmax} naux={aux.nao:4d} dE_J={eJ-eJfit:9.5f} Ha  force err vs exact-density HF per atom:',
                  np.linalg.norm(F - Fh, axis=1))
