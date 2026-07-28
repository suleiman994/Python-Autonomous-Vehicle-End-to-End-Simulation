# شرح مشروع End-to-End Autonomous Driving بالعربي

## الفكرة

المشروع يجمع:

- Sensors
- EKF Localization
- Object Tracking
- A-star Global Planning
- Local Trajectory Planning
- Low-Level Control
- Safety Supervisor

## التسلسل

Sensors تعطي Measurements.

EKF تقدّر Ego State.

LiDAR Detections تتحول إلى Global Frame.

Tracker تقدّر Position وVelocity للعوائق.

A-star تعطي Global Path.

Local Planner تختار Speed وYaw Rate.

Controller تحولها إلى Steering وAcceleration.

Safety Supervisor تعمل Override عند الخطر.

## نقطة مهمة

Planner لا تستخدم Ground Truth.

تستخدم EKF Estimate وObject Tracks.

Ground Truth موجودة للتقييم فقط.

## Multi-Rate

IMU أسرع من LiDAR.

LiDAR أسرع من GPS.

كل Subsystem تعمل حسب Sampling Rate الخاصة فيها.

## التالي

Phase 9 تركز على Dataset Analysis وMachine Learning.
