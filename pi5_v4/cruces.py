"""Segmentación complementaria para pruebas horizontales A-B-A de 60 cm."""
import argparse
from pathlib import Path
import numpy as np
from .retornos import leer, apoyos


def visitas(t,p,rotaciones,metros=.60):
    """Un cruce requiere entrar en la zona opuesta (histéresis 25/75 %).
    Medir el apoyo solo si el estimador se estabiliza cerca del extremo.
    Un apoyo ausente nunca se sustituye por el de otro ciclo.
    """
    if len(t)<3 or not 0<metros<float("inf"):
        raise ValueError("Serie demasiado corta o distancia incorrecta")
    d=np.linalg.norm(p[:,:2]-p[0,:2],axis=1)
    zona=0
    inicio=0
    grupos=[]
    for i,x in enumerate(d):
        if (zona==0 and x>=.75*metros) or (zona==1 and x<=.25*metros):
            grupos.append((zona,inicio,i))
            zona=1-zona
            inicio=i
    grupos.append((zona,inicio,len(t)))
    firmes = apoyos(t,p,rotaciones)
    resultado=[]
    for zona,i,j in grupos:
        # Conservamos el criterio original cuando hay reposo lineal y angular.
        buenos = [(a,b,x) for a,b,x,_ in firmes if t[i]<=a<=b<=t[j-1]
                  and abs(np.linalg.norm(x[:2]-p[0,:2])-zona*metros)<=.25*metros]
        if buenos:
            a,b,x = max(buenos,key=lambda m:m[1]-m[0])
            resultado.append(("AB"[zona],(a+b)/2,x,"estable"))
            continue
        # Ventana de unos 0,5 s a 10 Hz. Se retienen los centros estables.
        candidatos=[]
        for k in range(i,j):
            if abs(d[k]-zona*metros)>.25*metros: continue
            l,r=np.searchsorted(t,[t[k]-.26,t[k]+.26])
            l,r=max(l,i),min(r,j)
            if r-l<5 or t[r-1]-t[l]<.38 or np.diff(t[l:r]).max()>.15: continue
            if np.linalg.norm(p[l:r]-p[k],axis=1).max()<=.006:
                candidatos.append(k)
        lotes=np.split(candidatos,np.where(np.diff(candidatos)>1)[0]+1)
        mejor=max(lotes,key=len)
        if len(mejor):
            punto=np.median(p[mejor],axis=0)
            calidad="solo XYZ"
            tiempo=t[mejor].mean()
        else:
            punto=None
            calidad="sin apoyo"
            tiempo=t[i]
        resultado.append(("AB"[zona],tiempo,punto,calidad))
    return resultado


def ciclos(t,p,rotaciones,metros=.60):
    v=visitas(t,p,rotaciones,metros)
    for k in range(0,len(v)-2,2):
        a,b,c=v[k:k+3]
        if any(m[2] is None for m in (a,b,c)):
            yield k//2+1,c[1],"sin apoyo",None
            continue
        calidad="solo XYZ" if any(m[3]=="solo XYZ" for m in (a,b,c)) else "estable"
        yield k//2+1,c[1],calidad,(c[2]-a[2])*1000


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sesion",type=Path)
    parser.add_argument("tramos",type=int,nargs="+")
    parser.add_argument("--metros",type=float,default=.60)
    args=parser.parse_args()
    for n in args.tramos:
        t,p,R=leer(args.sesion/f"tramo_{n:03}"/"vio_trayectoria.csv")
        filas=list(ciclos(t,p,R,args.metros))
        print(f"Tramo {n:03} | {len(filas)} ciclos estimados | máximo horizontal {np.linalg.norm(p[:,:2]-p[0,:2],axis=1).max()*100:.1f} cm")
        print("Ciclo  centro(s)   apoyo     dX(mm)  dY(mm)  dZ(mm) cierre(mm)")
        for i,s,q,e in filas:
            print(f"{i:4} {s:10.1f}    {q:9}", "" if e is None else f"{e[0]:+7.1f} {e[1]:+7.1f} {e[2]:+7.1f} {np.linalg.norm(e):8.1f}")
