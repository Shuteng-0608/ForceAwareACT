// Right-arm SDK joint-drag packets and native-header feedback decoding.
#include "MarvinSDK.h"
#include <chrono>
#include <thread>

namespace {
using Clock = std::chrono::steady_clock;
Clock::time_point next_call{};
bool opened = false;
bool attempted = false;
template<class F> auto api(F fn) -> decltype(fn()) {
  std::this_thread::sleep_until(next_call);
  auto result = fn();
  next_call = Clock::now() + std::chrono::milliseconds(1);
  return result;
}
template<class F> int packet(F setter) {
  if (!opened) return -1;
  if (!api(OnClearSet)) return 0;
  if (!setter()) {
    (void)api(OnClearSet);
    return -1;
  }
  return api(OnSetSend) ? 1 : -1;
}
}

extern "C" {
long jd_sdk_version() { return api(OnGetSDKVersion); }
int jd_open(int a, int b, int c, int d) {
  if (attempted || a<0 || a>255 || b<0 || b>255 || c<0 || c>255 || d<0 || d>255) return -1;
  int byte_order = -1;
  if (api([&]{ return CheckSDKTypeCompat(&byte_order); }) < 0) return -1;
  attempted = true;
  opened = api([&]{ return OnLinkTo(a,b,c,d); });
  return opened ? 1 : -1;
}
int jd_read(double* values, int length) {
  if (!opened || !values || length != 35) return -1;
  DCSS feedback{};
  if (!api([&]{ return OnGetBuf(&feedback); })) return -1;
  const auto& o = feedback.m_Out[1];
  const auto& i = feedback.m_In[1];
  const auto& s = feedback.m_State[1];
  values[0]=o.m_OutFrameSerial; values[1]=s.m_CurState; values[2]=s.m_ERRCode;
  values[3]=i.m_ImpType; values[4]=i.m_DragSpType; values[5]=o.m_TipDI;
  values[6]=o.m_LowSpdFlag;
  for (int j=0;j<7;++j) {
    values[7+j]=o.m_FB_Joint_Pos[j]; values[14+j]=o.m_FB_Joint_Vel[j];
    values[21+j]=i.m_Joint_K[j]; values[28+j]=i.m_Joint_D[j];
  }
  return 1;
}
int jd_configure(double* k, double* d) {
  return packet([&]{ return api([&]{ return OnSetJointKD_B(k,d); }); });
}
int jd_enter_mode() {
  return packet([]{ return api([]{ return OnSetTargetState_B(ARM_STATE_TORQ); })
                         && api([]{ return OnSetImpType_B(1); }); });
}
int jd_drag(int enabled) {
  if (enabled!=0 && enabled!=1) return -1;
  return packet([&]{ return api([&]{ return OnSetDragSpace_B(enabled); }); });
}
int jd_idle() {
  return packet([]{ return api([]{ return OnSetTargetState_B(ARM_STATE_IDLE); }); });
}
int jd_close() {
  if (!attempted) return 1;
  opened=false; attempted=false;
  return api(OnRelease) ? 1 : -1;
}
}
