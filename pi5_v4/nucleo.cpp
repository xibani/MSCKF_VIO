// Etapa 41. Núcleos numéricos de tamaño fijo. ABI C, double, orden por filas.
// No se usa -ffast-math. La validación de tamaños se realiza en nativo.py.
#include <cmath>
#include <algorithm>
#include <cstdint>

namespace {
void hat(const double *x, double *h) {
    h[0]=h[4]=h[8]=0;
    h[1]=-x[2]; h[2]=x[1]; h[3]=x[2]; h[5]=-x[0]; h[6]=-x[1]; h[7]=x[0];
}
inline void mul(const double* a,const double* b,double* c,bool trans=false) {
    for(int i=0;i<3;i++) for(int j=0;j<3;j++) {
        double s=0;
        for(int k=0;k<3;k++) s+=a[3*i+k]*b[trans?3*j+k:3*k+j];
        c[3*i+j]=s;
    }
}
// Rodrigues y jacobiano derecho comparten H, H², seno y coseno.
void exp_jr(const double *w,double dt,double *E,double *J) {
    double x[3],H[9],H2[9],q=0;
    for(int i=0;i<3;i++){ x[i]=w[i]*dt; q+=x[i]*x[i]; }
    hat(x,H); mul(H,H,H2);
    double a,b,c;
    if(q<1e-12){a=1-q/6; b=0.5-q/24; c=1./6-q/120;}
    else {
        const double t=std::sqrt(q),s=std::sin(t);
        a=s/t; b=(1-std::cos(t))/q; c=(t-s)/(q*t);
    }
    for(int k=0;k<9;k++){
        E[k]=(k%4==0)+a*H[k]+b*H2[k];
        J[k]=(k%4==0)-b*H[k]+c*H2[k];
    }
}
}

// Estado empaquetado: R(9), v(3), p(3), jacobiano 9x6, covarianza 15x15.
// Se llama después de descontar los sesgos lineales, en el marco de la IMU.
extern "C" void paso(double *estado,const double *wa,const double *ruido,double dt,int cov) {
    double *v=estado+9,*p=estado+12,*J=estado+15,*S=estado+69;
    double E[9],Eh[9],Jr[9],Jh[9],Rh[9],H[9],Ra[9],D[9],U[9],Rn[9];
    exp_jr(wa,dt,E,Jr); exp_jr(wa,0.5*dt,Eh,Jh);
    mul(estado,Eh,Rh); mul(estado,E,Rn); hat(wa+3,H);
    mul(Rh,H,Ra); mul(Ra,Eh,D,true); mul(Ra,Jh,U);
    // F = [ A, -Bg, -Ba ; 0, I ]. Conservar la velocidad anterior para p.
    double F[15][15]={};
    for(int i=0;i<15;i++) F[i][i]=1;
    for(int i=0;i<3;i++){
        double acc=0;
        for(int j=0;j<3;j++){
            const int k=3*i+j;
            acc+=Rh[k]*wa[j+3];
            F[i][j]=E[3*j+i];
            F[i+3][j]=-D[k]*dt;
            F[i+6][j]=-0.5*D[k]*dt*dt;
            F[i][j+9]=-Jr[k]*dt;
            F[i+3][j+9]=U[k]*(0.5*dt)*dt;
            F[i+6][j+9]=0.5*U[k]*(0.5*dt)*dt*dt;
            F[i+3][j+12]=-Rh[k]*dt;
            F[i+6][j+12]=-0.5*Rh[k]*dt*dt;
        }
        F[i+6][i+3]=dt;
        p[i]+=v[i]*dt+0.5*acc*dt*dt;
        v[i]+=acc*dt;
    }
    std::copy_n(Rn,9,estado);
    double nuevo[54];
    for(int i=0;i<9;i++) for(int j=0;j<6;j++){
        double s=0;
        for(int k=0;k<9;k++) s+=F[i][k]*J[6*k+j];
        nuevo[6*i+j]=s+F[i][9+j];
    }
    std::copy_n(nuevo,54,J);
    if(!cov) return;
    // Q es diagonal. No formar G ni Q completas. Las seis últimas filas
    // de F son identidad. Propagar los dos triángulos antes de simetrizar.
    double T[15][15]={},C[15][15]={};
    for(int i=0;i<15;i++) for(int k=0;k<15;k++) if(F[i][k]!=0)
        for(int j=0;j<15;j++) T[i][j]+=F[i][k]*S[k*15+j];
    for(int i=0;i<15;i++) for(int j=0;j<15;j++){
        double s=0;
        for(int k=0;k<15;k++) s+=T[i][k]*F[j][k];
        if(i<9 && j<9) for(int k=0;k<6;k++)
            s+=F[i][k+9]*(ruido[k/3]/dt)*F[j][k+9];
        if(i==j && i>=9) s+=ruido[2+(i-9)/3]*dt;
        C[i][j]=s;
    }
    for(int i=0;i<15;i++) for(int j=0;j<15;j++)
        S[15*i+j]=0.5*(C[i][j]+C[j][i]);
}

// Un factor visual solo toca seis componentes por pose y tres del punto.
// Acumular directamente en los bloques, sin crear un Hessiano 15×15 por pista.
extern "C" void acumular(int n,int nx,int nl,const int64_t *indices,
    const double *J,const double *r,const double *peso,
    double *xx,double *xl,double *ll,double *bx,double *bl) {
    for(int q=0;q<n;q++){
        const int h=indices[3*q], j=indices[3*q+1], l=indices[3*q+2];
        int x[12]={15*h,15*h+1,15*h+2,15*h+6,15*h+7,15*h+8,
                   15*j,15*j+1,15*j+2,15*j+6,15*j+7,15*j+8};
        const double *a=J+30*q,*b=a+15;
        for(int i=0;i<15;i++){
            const double u=peso[q]*a[i],v=peso[q]*b[i];
            const double d=u*r[2*q]+v*r[2*q+1];
            if(i<12){
                bx[x[i]]+=d;
                for(int k=0;k<12;k++) xx[nx*x[i]+x[k]]+=u*a[k]+v*b[k];
                for(int k=0;k<3;k++) xl[nl*x[i]+3*l+k]+=u*a[12+k]+v*b[12+k];
            }else{
                bl[3*l+i-12]+=d;
                for(int k=0;k<3;k++) ll[9*l+3*(i-12)+k]+=u*a[12+k]+v*b[12+k];
            }
        }
    }
}
