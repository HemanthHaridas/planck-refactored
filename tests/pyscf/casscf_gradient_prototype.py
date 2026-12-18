"""Prototype behind docs/CASSCF_GRADIENTS_SCOPE.md: the state-specific CASSCF
gradient with a separable active 2-RDM, against PySCF and energy differences."""
import numpy as np
from pyscf import gto,scf,mcscf,ao2mo
from pyscf.grad import rhf as rg
np.set_printoptions(precision=8,suppress=True)
def mol(R,basis='sto-3g',q=0,s=0,cart=True): return gto.M(atom=[[a,tuple(x)] for a,x in R],basis=basis,charge=q,spin=s,cart=cart,verbose=0,unit='Bohr')
def solve(m,no,ne,tol=1e-12,g=1e-7,mo=None):
    mf=(scf.ROHF if m.spin else scf.RHF)(m); mf.conv_tol=1e-13; mf.kernel()
    mc=mcscf.CASSCF(mf,no,ne); mc.conv_tol=tol; mc.conv_tol_grad=g; mc.fcisolver.conv_tol=1e-14; mc.max_cycle_macro=200; mc.kernel(mo); return mf,mc
def mine(mc):
    """SS gradient with the active cumulant-free 2-RDM as a sum of separable densities"""
    m=mc.mol; C=mc.mo_coeff; nc,na=mc.ncore,mc.ncas; no=nc+na; d1,d2=mc.fcisolver.make_rdm12(mc.ci,na,mc.nelecas)
    Cc,Ca=C[:,:nc],C[:,nc:no]; Dc=2*Cc@Cc.T; Da=Ca@d1@Ca.T; D=Dc+Da
    eri=m.intor('int2e'); G=lambda P:np.einsum('pqrs,rs->pq',eri,P)-.5*np.einsum('prqs,rs->pq',eri,P)
    h=mc.get_hcore(); Co=C[:,:no]; FI=h+G(Dc); FA=G(Da)
    F=np.zeros((no,no)); F[:,:nc]=2*Co.T@(FI+FA)@Cc; F[:,nc:]=Co.T@FI@Ca@d1
    ga=np.einsum('pqrs,pi,qu,rv,sw->iuvw',eri,Co,Ca,Ca,Ca,optimize=True); F[:,nc:]+=np.einsum('iuvw,tuvw->it',ga,d2)
    asym=abs(F-F.T).max(); W=Co@(F+F.T)/2@Co.T
    # pair-symmetrized 2-RDM -> eigenvectors
    d=(d2+d2.transpose(1,0,2,3)+d2.transpose(0,1,3,2)+d2.transpose(1,0,3,2))/4; w,V=np.linalg.eigh(d.reshape(na*na,-1)); keep=abs(w)>1e-13
    L=[(l,Ca@V[:,k].reshape(na,na)@Ca.T) for k,l in enumerate(w) if keep[k]]
    e1=-m.intor('int2e_ip1'); s1=-m.intor('int1e_ipovlp'); hd=rg.Gradients(mc._scf).hcore_generator(m); de=np.zeros((m.natm,3))
    J=lambda P:np.einsum('xpqrs,rs->xpq',e1,P); K=lambda P:np.einsum('xprqs,rs->xpq',e1,P)
    Vc=J(Dc)-.5*K(Dc); Va=J(Da)-.5*K(Da); JL=[J(P) for _,P in L]
    for A,(_,_,p0,p1) in enumerate(m.aoslice_by_atom()):
        x=np.einsum('xpq,pq->x',hd(A),D)-2*np.einsum('xpq,pq->x',s1[:,p0:p1],W[p0:p1])
        x+=2*np.einsum('xpq,pq->x',Vc[:,p0:p1],D[p0:p1])+2*np.einsum('xpq,pq->x',Va[:,p0:p1],Dc[p0:p1])
        x+=2*sum(l*np.einsum('xpq,pq->x',j[:,p0:p1],P[p0:p1]) for (l,P),j in zip(L,JL)); de[A]=x
    return de+rg.grad_nuc(m),len(L),asym
wat=[['O',(0,0,0)],['H',(1.43355,0,0.95296)],['H',(-1.43355,0,0.95296)]]
hooh=[['O',(0.1,1.38,-0.1)],['O',(-0.1,-1.36,-0.12)],['H',(1.55,1.75,0.95)],['H',(-1.3,-1.9,1.12)]]
for name,R,b,no,ne,cart in (('LiH CAS(2,2) sto-3g',[['Li',(0,0,0)],['H',(0,0,1.6/0.529177210544)]],'sto-3g',2,2,True),('water CAS(4,4) sto-3g',wat,'sto-3g',4,4,True),('H2O2 C1 CAS(4,4) 6-31g*',hooh,'6-31g*',4,4,False)):
    m=mol(R,b,cart=cart); mf,mc=solve(m,no,ne); ref=mc.nuc_grad_method().kernel(); g,nk,asym=mine(mc); hf=mf.nuc_grad_method().kernel()
    print(f'{name}: E={mc.e_tot:.10f} conv={mc.converged} |separable-PySCF|={abs(g-ref).max():.1e} terms={nk} (na^2={no*no}) |HF-CAS grad|max={abs(hf-ref).max():.4f}')
    h=1e-3; a,c=len(R)-1,2; e=[]
    for s in(1,-1):
        Q=[[x,list(y)] for x,y in R]; Q[a][1][c]+=s*h; m2=mol(Q,b,cart=cart); e.append(solve(m2,no,ne,mo=mcscf.project_init_guess(mcscf.CASSCF(scf.RHF(m2).run(conv_tol=1e-13),no,ne),mc.mo_coeff,m))[1].e_tot)
    print(f'   FD: {(e[0]-e[1])/(2*h):.8f} analytic {ref[a,c]:.8f}')
    for t in(1e-3,1e-4,1e-5,1e-6):
        x=solve(m,no,ne,tol=1e-14 if t<1e-4 else 1e-6,g=t)[1]; gx,_,asy=mine(x); print(f'   conv_tol_grad {t:.0e}: generalized-Fock asymmetry {asy:.1e}, gradient error {abs(gx-ref).max():.1e}')
m=mol(wat); mf=scf.RHF(m).run(conv_tol=1e-13); sa=mcscf.CASSCF(mf,4,4).state_average_([.5,.5]); sa.conv_tol=1e-12; sa.conv_tol_grad=1e-7; sa.kernel()
for k in(0,1):
    g=sa.nuc_grad_method().kernel(state=k); C=sa.mo_coeff
    t=mcscf.CASCI(mf,4,4); t.mo_coeff=C; t.ci=sa.ci[k]; t.ncore=3
    class B: pass
    b=B(); b.mol=m; b.mo_coeff=C; b.ncore=sa.ncore; b.ncas=4; b.nelecas=sa.nelecas; b.ci=sa.ci[k]; b.fcisolver=mcscf.CASSCF(mf,4,4).fcisolver; b.get_hcore=mf.get_hcore; b._scf=mf
    u,_,asy=mine(b); print(f'SA-2 water root {k}: |no-response - full|max={abs(u-g).max():.4f} (generalized-Fock asymmetry {asy:.3f})')
