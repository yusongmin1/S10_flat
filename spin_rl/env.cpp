// Batched MuJoCo S10 environment. The policy acts in a frame whose +x end lifts.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>
#include <omp.h>
using namespace std;
// Two curricula use the same observations, actions and PD motors.
#ifdef BALANCE_STAGE
constexpr bool balance=true;
#else
constexpr bool balance=false;
#endif
#ifdef SOFT_STAGE
constexpr bool soft=true;
#else
constexpr bool soft=false;
#endif
#ifdef SINGLE_STAGE
constexpr bool single=true;
#else
constexpr bool single=false;
#endif
#ifdef SINGLE_WARMUP
constexpr bool warmup=true;
#else
constexpr bool warmup=false;
#endif
constexpr int OBS=61, ACT=16, SUB=3;
constexpr double DT=.004, STEP=SUB*DT;
double sq(double x){return x*x;}
double smooth(double x){x=clamp(x,0.,1.);return x*x*(3-2*x);}
struct Goal {
    double p, pitch, rate, height, leg[8];
    double transfer=0, lift=0, lean=0;
    double joint(int j, int a) const {
        double q=leg[(j/2)*4+a];
        if(!single || j<2) return q;
        if(j==2) return q+transfer*array<double,3>{warmup?.07:.23,.17,-.17}[a];
        return q+transfer*array<double,3>{0.,-.15,.13}[a]+lift*array<double,3>{-.09,warmup?.87:1.29,-.30}[a];
    }
    Goal(double time, double speed){
        p=smooth((time-1.45)/1.16)-smooth((time-3.85)/1.16);
        pitch=1.45*p;
        rate=speed*(smooth(time/1.05)-smooth((time-5.65)/1.05));
        double x=-.122+.165*smooth(p/(balance?.50:.33)), h=.258+.178*p;
        height=h+.081;
        if(single){
            // Transfer to the left leg. The other lower leg folds clear of the floor.
            transfer=smooth((time-1.94)/.53)-smooth((time-4.03)/.53);
            lift=smooth((time-2.29)/.35)-smooth((time-3.86)/.35);
            lean=-.205*transfer;
            height+=.006*transfer;
        }
        auto pose=[&](int end,double dx,double dz,double ab){
            int k=end>0?0:4;
            leg[k]=ab;
            leg[k+2]=end*2*acos(min(.999,hypot(dx,dz)/.36));
            leg[k+1]=atan2(dx,dz)-.5*leg[k+2];
            leg[k+3]=0;
        };
        pose(1,-.1057+(balance?.145*p:.08*smooth(p/.28)+.065*p),.258-.064*p,-.12*p);
        pose(-1,x*cos(pitch)-h*sin(pitch)+.2277,x*sin(pitch)+h*cos(pitch),0);
    }
};
struct State {
    mjModel* m;
    mjData* d;
    int wheels[4],side=1;
    double time=0,speed=0,pitch,roll,wz,vx,vy,wx,wy,cf[4],lat[4],gap,sep;
    double last[ACT]={},torque[ACT]={};
    bool hit;
    mt19937 rng;
    State(mjModel* model,int seed):m(model),d(mj_makeData(m)),rng(seed){
        for(int j=0;j<4;j++) wheels[j]=mj_name2id(m,mjOBJ_BODY,array<const char*,4>{"fl_wheel","fr_wheel","hl_wheel","hr_wheel"}[j]);
    }
    ~State(){mj_deleteData(d);}
    int idx(int j)const{return side==1?j:(j^2);}
    double randu(){return generate_canonical<double,32>(rng);}
    void reset(double start, double target,int end,double noise){
        mj_resetData(m,d);
        side=end;time=start;speed=target;
        Goal g(time,speed);
        double th=side*(g.pitch+noise*.07*(2*randu()-1));
        d->qpos[2]=g.height+.003;
        d->qpos[3]=cos(th/2);d->qpos[5]=-sin(th/2);
        if(single){
            double qx[4]={cos(g.lean/2),sin(g.lean/2),0,0};
            mju_mulQuat(d->qpos+3,qx,d->qpos+3);
        }
        d->qvel[3]=sin(th)*side*g.rate;
        d->qvel[5]=cos(th)*side*g.rate;
        d->qvel[0]=side*g.rate*.024;
        d->qvel[4]=noise*.2*(2*randu()-1);
        for(int j=0;j<4;j++){
            int k=idx(j)*4,l=(j/2)*4;
            for(int a=0;a<3;a++)
                d->qpos[7+k+a]=g.joint(j,a)*(a?side:(j%2?-1:1))+noise*.012*(2*randu()-1);
            d->qvel[9+k]=side*g.rate*(j%2?-.181:.181)/.081;
        }
        fill(last,last+ACT,0.);
        mj_forward(m,d);
        sense();
    }
    void flip(){
        side=-side;
        speed=-speed;
        time=1.10;
        fill(last,last+ACT,0.);
        sense();
    }
    void sense(){
        auto R=d->xmat+9;
        double c=R[4],s=-R[1],n=hypot(c,s)+1e-10;
        c/=n;s/=n;
        pitch=side*atan2(R[6],R[8]);
        roll=asin(clamp(R[7],-1.,1.));
        double w[3];mju_mulMatVec3(w,R,d->qvel+3);
        wz=side*w[2];wx=c*w[0]+s*w[1];wy=side*(c*w[1]-s*w[0]);
        vx=side*(c*d->qvel[0]+s*d->qvel[1]);vy=c*d->qvel[1]-s*d->qvel[0];
        gap=1;sep=1;
        for(int j=0;j<2;j++){
            auto f=d->xpos+3*wheels[j],b=d->xpos+3*wheels[j+2];
            gap=min(gap,mju_dist3(f,b));
            sep=min(sep,(f[0]-b[0])*R[0]+(f[1]-b[1])*R[3]+(f[2]-b[2])*R[6]);
        }
    }
    void obs(float* o){
        Goal g(time,speed),g1(time+.16,speed);
        int a=0;
        o[a++]=g.p;o[a++]=(g1.p-g.p)*5;o[a++]=g.rate*.2;o[a++]=g1.rate*.2;
        o[a++]=(pitch-g.pitch)*4;o[a++]=(roll-g.lean)*6;o[a++]=(wz-g.rate)*.4;
        o[a++]=wx*.5;o[a++]=wy*.5;o[a++]=vx;o[a++]=vy;
        o[a++]=d->qvel[2];o[a++]=(d->qpos[2]-g.height)*10;
        for(int j=0;j<4;j++){
            int k=idx(j)*4;
            for(int l=0;l<3;l++)
                o[a++]=10*(d->qpos[7+k+l]*(l?side:(j%2?-1:1))-g.joint(j,l));
            for(int l=0;l<4;l++)
                o[a++]=d->qvel[6+k+l]*(l?side:(j%2?-1:1))*(l==3?.05:.15);
        }
        for(int j=0;j<4;j++) o[a++]=(d->xpos[3*wheels[idx(j)]+2]-.081)*4;
        for(double x:last)o[a++]=x;
        for(int k=0;k<a;k++)o[k]=clamp(o[k],-5.f,5.f);
    }
    double step(const float* action,bool& done,double level=1.,double* trace=nullptr){
        Goal g(time,speed);
        double effort=0,slew=0,pose=0;
        double u[ACT];
        for(int a=0;a<ACT;a++){
            double value=clamp(double(action[a]),-2.5,2.5);
            if(soft){
                // Reduce policy authority on leg targets during four-wheel support.
                // Fade all 16 commands to PD hold at zero requested speed.
                value=(.8*value+.2*last[a])*min(1.,abs(g.rate)/1.6);
                if(a%4!=3) value*=.46+.54*smooth(g.p/.20);
            }
            slew+=sq(value-last[a]);effort+=sq(value);
            last[a]=value;
        }
        for(int j=0;j<4;j++){
            int k=idx(j)*4,l=(j/2)*4;
            for(int a=0;a<3;a++)
                u[k+a]=(g.joint(j,a)+(a?.145:.105)*last[j*4+a])*(a?side:(j%2?-1:1));
            // Common and differential wheel speeds, independent for each axle.
            u[k+3]=side*18*(last[2*l+3]+(j%2?-1:1)*last[2*l+7]);
        }
        fill(cf,cf+4,0.);fill(lat,lat+4,0.);hit=false;
        for(int sub=0;sub<SUB;sub++){
            for(int k=0;k<ACT;k++){
                double cmd=k%4==3?.5*(u[k]-d->qvel[6+k]):220*(u[k]-d->qpos[7+k])-4.5*d->qvel[6+k];
                double bound=k%4==3?14:50;
                torque[k]=d->qfrc_applied[6+k]=clamp(cmd,-bound,bound);
            }
            // Separate physical samples from 12 ms policy averages for contact verification.
            double *sample=trace?trace+sub*32:nullptr;
            if(sample){
                copy(d->qpos,d->qpos+23,sample);
                fill(sample+23,sample+27,0.);
            }
            mj_step(m,d);
            if(sample){
                for(int j=0;j<4;j++){
                    int body=wheels[j];
                    double tilt=abs(d->xaxis[3*(body-1)+2]);
                    sample[27+j]=d->xpos[3*body+2]-.081*sqrt(max(0.,1.-tilt*tilt))-.0185*tilt;
                }
                sample[31]=atan2(d->xmat[9+6],d->xmat[9+8]);
            }
            for(int k=0;k<d->ncon;k++){
                auto& c=d->contact[k];
                int a=m->geom_bodyid[c.geom1],b=m->geom_bodyid[c.geom2];
                if(a!=0 || b%4!=1 || b<5){hit=true;continue;}
                int j=idx((b-5)/4);
                double f[6],world[3];
                mj_contactForce(m,d,k,f);
                mju_mulMatTVec3(world,c.frame,f);
                if(sample)sample[23+idx(j)]+=world[2];
                cf[j]+=world[2]/SUB;
                auto axis=d->xaxis+3*(b-1);
                lat[j]+=(world[0]*axis[0]+world[1]*axis[1])/(SUB*max(.1,hypot(axis[0],axis[1])));
            }
        }
        time+=STEP;
        sense();
        Goal target(time,speed);
        for(int j=0;j<4;j++)
            for(int l=0;l<3;l++) pose+=sq(d->qpos[7+4*idx(j)+l]*(l?side:(j%2?-1:1))-target.joint(j,l));
        double err=pitch-target.pitch, yerr=wz-target.rate;
        double dist=hypot(d->qpos[0],d->qpos[1]);
        bool four=target.p<.015;
        double load=0,latcost=0;
        for(int j=0;j<4;j++){
            load+=(cf[j]>3)==(four || j==2 || (j==3 && target.lift<.5));
            latcost+=abs(lat[j]);
        }
        done=hit || gap<.185 || abs(roll)>.62 || abs(err)>.72 || d->qpos[2]<.17 || dist>1.25;
        double reward=.45+2.2*exp(-13*sq(err))+(balance?1.65*exp(-.36*sq(yerr)):2.5*exp(-.32*sq(yerr))-.32*abs(yerr))
            +.7*exp(-20*sq(roll-target.lean))+.55*exp(-2*sq(vx)-2*sq(vy))+.55*exp(-6*sq(dist))
            +.25*load-.35*pose-.012*effort-.035*slew-.0022*latcost
            -25*max(0.,.223-gap)-.3*sq(wx)-.10*sq(wy+(Goal(time+.02,speed).pitch-target.pitch)/.02);
        if(level>1.) reward-=min(2.,level-1.)*(sq(last[7]-.155*target.rate)+sq(last[15]-.155*target.rate));
        if(four)reward-=6*abs(sep-.244);
        if(level<0){
            // Refinement on connected spins, landing, tyre load and braking.
            reward+=1.4*exp(-5*sq(vx)-6*sq(vy))+.8*exp(-8*sq(dist))
                +.7*exp(-36*sq(roll-target.lean))-.07*slew-.45*pose;
            if(four){
                double light=*min_element(cf,cf+4);
                reward+=.6*(load-3)+1.2*min(1.,light/22.)-9*abs(sep-.242);
                if(abs(target.rate)<.3)
                    reward+=2.*exp(-20*sq(vx)-20*sq(vy)-3*sq(wz))-.14*effort;
            }
            for(double force:lat) reward-=.00025*sq(max(0.,abs(force)-40.));
            reward-=60*max(0.,.214-gap);
            if(soft){
                reward-=2.5*sq(roll-target.lean)+.9*sq(err)+.7*min(2.,sq(vx)+sq(vy));
                for(double f:cf) reward-=.0003*sq(max(0.,f-125));
                if(four) reward+=.9*(load-3)+.75*exp(-15*sq(vx)-15*sq(vy));
            }
        }
        if(single && target.transfer>0.){
            const double z=d->xpos[3*wheels[idx(3)]+2]-.081;
            const bool alone=cf[2]>50 && cf[0]+cf[1]+cf[3]<1.;
            reward+=target.lift*(3.0*alone+2.*clamp(z/.075,0.,1.)
                 +1.3*exp(-sq((cf[2]-185.)/90.))-1.5*min(1.,cf[3]/60.))
                 +target.transfer*(1.5*exp(-16*sq(roll-target.lean))
                 -.09*sq(wx)-.5*sq(vy));
        }
        if(single && !warmup){
            reward+=target.lift*(1.5*exp(-4*sq(vx)-5*sq(vy))+1.2*exp(-18*sq(roll-target.lean))
                    +.8*exp(-sq(wz-target.rate)) - .04*sq(wx) - 2.*min(1.,cf[3]/30.));
            reward+=.9*exp(-4*sq(dist))-.35*min(3.,sq(vx)+sq(vy));
        }
        if(done)reward-=12;
        return max(-25.,reward)*.2;
    }
};
using Batch=vector<State*>;
extern "C" {
Batch* create(mjModel* m,int n,int seed){
    auto v=new Batch;
    for(int k=0;k<n;k++) v->push_back(new State(m,seed+7919*k));
    return v;
}
void destroy(Batch* v){for(auto p:*v)delete p;delete v;}
void batch(Batch* v,float* act,float* obs,float* reward,float* done,int first,int threads,float level){
#pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<(int)v->size();i++){
        auto& s=*(*v)[i];
        bool terminal=false;
        if(!first)reward[i]=s.step(act+ACT*i,terminal,level);
        if(level<0 && !terminal && !first && s.time>=5.365 && s.time<5.377 && s.randu()<.42){
            s.flip();
        }
        if(first || terminal || s.time>=(level<0?7.8:7.15)){
            double start=s.randu()<.20?0.:s.randu()*6.65;
            double speed=(balance?4.8+.8*s.randu():3.7+1.5*s.randu())*(s.randu()<.5?-1:1);
            s.reset(start,speed,s.randu()<.5?-1:1,level<0?1.:min(1.f,level));
            done[i]=1;
        } else done[i]=0;
        s.obs(obs+OBS*i);
    }
}
}

extern "C" void begin_eval(Batch* v,float* obs,double speed,int side,double start,double noise){
    auto& s=*v->at(0);
    s.reset(start,side*speed,side,noise);
    s.obs(obs);
}
extern "C" int evaluate_step(Batch* v,float* act,float* obs,double* row, int flip, double* trace){
    auto& s=*v->at(0);
    bool terminal=false;
    double reward=s.step(act,terminal,1.,trace);
    auto d=s.d;
    copy(d->qpos,d->qpos+23,row);
    copy(s.torque,s.torque+16,row+23);
    for(int j=0;j<4;j++){
        row[39+j]=s.cf[s.idx(j)];
        row[43+j]=s.lat[s.idx(j)];
    }
    auto R=d->xmat+9;
    row[47]=atan2(-R[1],R[4]);
    row[48]=s.pitch*s.side;
    row[49]=s.roll;
    row[50]=s.wz*s.side;
    row[51]=s.gap; row[52]=s.sep;
    row[53]=reward;
    Goal g(s.time,s.speed);
    row[54]=g.pitch*s.side;
    row[55]=g.rate*s.side;
    row[56]=s.hit;
    row[57]=s.vx*s.side;row[58]=s.vy;
    if(flip) s.flip();
    s.obs(obs);
    return terminal;
}
