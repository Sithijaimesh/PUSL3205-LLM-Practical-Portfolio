# Discussion Summary – EcoReward

## Overview

This document summarises the main design points represented in the group's EcoReward presentation and presentation script. It is based on the final project materials; add or adjust details if your group discussed other ideas that are not included here.

## 1. Understanding the problem

The selected challenge was the everyday use of single-use plastic by university students. The project materials identify three reasons the problem continues:

- Disposable cups, bottles, and containers are commonly used.
- Reusable choices can require extra effort, so convenience often wins.
- Students may not receive an immediate benefit for choosing a low-plastic option.

The group framed the design challenge as rewarding real actions that reduce plastic use, rather than rewarding students simply for not doing something.

## 2. Agreed product direction

The final concept is **EcoReward**, a reward system connected to a student's university ID. The concept uses a simple process: scan the ID, verify a plastic-reducing action, add EcoPoints, and allow the student to redeem rewards.

This approach connects an everyday action with immediate feedback and a visible reward balance.

## 3. Point-system decisions

The point values in the final concept are:

- Reusable coffee cup: 5 points.
- Refill a reusable water bottle: 3 points.
- Plastic-free packaging: 4 points.
- Return a reusable food container: 5 points.
- Buy a single-use plastic bottle: 0 points.
- Take no action: 0 points.

A key design decision is that students earn points for verified positive actions. The system does not reward buying single-use plastic or doing nothing.

## 4. Role of the LLM

The project separates the reward rules from the LLM's responsibilities. Fixed rules calculate EcoPoints. The LLM supports the student through personalised tips, explanations of points, and weekly activity summaries.

This separation was included to keep the reward calculation consistent and understandable while still using the LLM to make the app more helpful and engaging.

## 5. Prototype and rewards

The presentation mock-up shows a student scanning an ID at campus checkout and selecting a reusable cup. The mock-up then displays the points earned and the student's progress. Campus credit is used as an example reward.

The prototype communicates the intended user experience; it does not demonstrate a fully implemented or operating reward system.

## 6. Verification point to consider

The presentation script notes that the group may be asked how the system confirms that a reusable item was actually used. It mentions a camera or scan check at the point of use, or staff confirmation at checkout, as possible answers. These are suggested verification approaches, not a final technical design. The group should decide which approach is realistic for its intended campus setting.

## 7. Conclusion

The final concept aims to make plastic-reducing choices more visible and rewarding for university students. Its main design principles are to reward verified positive actions, use clear fixed rules for points, and use the LLM for guidance and explanations rather than direct reward decisions.

